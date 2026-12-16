"""Matrix acceleration inside ordinary source control flow."""
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Buffer, Kernel, Schedule, cond, for_loop, input_tensor, jit, kernel, load_block, store_block, while_loop
from aks.arm import lower_sme, lower_sve
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.source_memory import buffer_input
from test_auto_schedule import TARGET, offline_compiler


def tiled_product(a: Buffer, b: Buffer, destination: Buffer, initial, count):
    value = initial
    for i in range(count):
        left = load_block(a, (0, i * 8), (16, 8))
        right = load_block(b, (i * 8, 0), (8, 32))
        value = value + left @ right
    store_block(destination, (0, 0), value)
    return value


def block_graph(k=19):
    return kernel(tiled_product).trace(buffer_input('a', (13, k)), buffer_input('b', (k, 29)),
        buffer_input('destination', (13, 29)), input_tensor('initial', (16, 32)),
        input_tensor('count', (), 'i32'))


def walk(block):
    for instruction in block:
        yield instruction
        yield from walk(instruction.body)


def recurrence_graph(kind):
    shape = (2, 5, 5) if kind == 'batched' else (5, 5)
    x, matrix = input_tensor('x', shape), input_tensor('matrix', (5, 5))
    count = input_tensor('count', (), 'i32')
    if kind == 'conditional':
        value = cond(count > 0, lambda a, b: a @ b, lambda a, b: a, captures=(x, matrix))
    elif kind == 'while':
        value, _ = while_loop(lambda s, i, b: i > 0, (x, count),
                             lambda s, i, b: (s @ b, i - 1), captures=(matrix,))
    else:
        value = for_loop(count, x, lambda i, s, b: s @ b, captures=(matrix,))
    return Kernel('recurrence_' + kind, value)


class RegionSMETests(unittest.TestCase):
    def test_reproducer_reference_and_sve_control(self):
        rng = np.random.default_rng(42)
        for k in (0, 3, 19):
            graph = block_graph(k)
            a, b = rng.normal(size=(13, k)).astype('f4'), rng.normal(size=(k, 29)).astype('f4')
            initial = rng.normal(size=(16, 32)).astype('f4')
            for count in (0, 1, (k + 7) // 8):
                destination = np.zeros((13, 29), 'f4')
                got, = graph.interpret(a=a, b=b, destination=destination, initial=initial,
                                      count=np.array(count, 'i4'))
                wanted = initial.copy()
                stop = min(k, count * 8)
                wanted[:13, :29] += a[:, :stop] @ b[:stop]
                np.testing.assert_allclose(got, wanted, rtol=2e-5, atol=2e-5)
                np.testing.assert_allclose(destination, wanted[:13, :29], rtol=2e-5, atol=2e-5)
        program = lower_sve(block_graph(), Schedule(matrix_engine='sve', tile=(1, 16, 1)), TARGET)
        self.assertNotIn('arm_mopa', [i.op for i in walk(program.body)])

    def test_sme_region_in_source_loop(self):
        graph = block_graph()
        program = lower_sme(graph, Schedule(matrix_engine='sme', workspace_reuse=True), TARGET)
        instructions = tuple(walk(program.body))
        self.assertTrue(any(i.op == 'arm_stream' for i in instructions))
        self.assertTrue(any(i.op == 'arm_mopa' for i in instructions))
        for region in (i for i in instructions if i.op == 'arm_stream'):
            self.assertFalse(any(i.op in {'arm_gather', 'reference_read', 'reference_vector_read'}
                                 for i in walk(region.body)))
        for emitter in (ArmCEmitter, ArmLLVMEmitter):
            self.assertIn('aks_sme_panel_', emitter().emit(program))

    def test_llvm_verification_regions_lengths_and_rotation(self):
        from llvmlite import binding
        for graph in (block_graph(), *(recurrence_graph(k) for k in ('for', 'while', 'conditional', 'batched'))):
            for sve, sme in ((512, 512), (128, 512), (512, 128)):
                target = replace(TARGET, sve_bits=sve, sme_bits=sme)
                schedule = Schedule(matrix_engine='sme', tile=(sme // 32, sme // 16, 32),
                                    state_rotation=True, workspace_reuse=True)
                program = lower_sme(graph, schedule, target)
                source = ArmLLVMEmitter().emit(program)
                binding.parse_assembly(source).verify()
                self.assertIn('llvm.aarch64.sme.mopa', source)
                self.assertIn('aarch64_pstate_sm_body', source)
                # The ordinary driver must not inherit streaming mode.
                driver = next(line for line in source.splitlines() if line.startswith('attributes #90'))
                self.assertNotIn('aarch64_pstate_sm_body', driver)

    def test_default_selection_and_runtime_capabilities(self):
        from aks.auto_schedule import _default_schedule
        compiler, graph = offline_compiler(), block_graph()
        for backend in ('c', 'llvm'):
            schedule = _default_schedule(graph, compiler=compiler, target=TARGET, backend=backend)
            self.assertEqual(schedule.matrix_engine, 'sme')
            _, flags, metadata = compiler._source(graph, backend, schedule, TARGET)
            self.assertIn('-march=armv9-a+sme', flags)
            self.assertEqual(metadata['target']['sme_bits'], 512)
            self.assertEqual(metadata['target']['sve_bits'], 512)
            sve = replace(TARGET, features=('sve',), sme_bits=None)
            schedule = _default_schedule(graph, compiler=compiler, target=sve, backend=backend)
            self.assertEqual(schedule.matrix_engine, 'sve')

    def test_explicit_unsupported_policy_is_not_ignored(self):
        with self.assertRaisesRegex(NotImplementedError, 'k_pipeline'):
            lower_sme(block_graph(), Schedule(matrix_engine='sme', k_pipeline=True), TARGET)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeRegionSMETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'region-sme'
        cls.root.mkdir(parents=True, exist_ok=False)
        cls.compiler = Compiler(cache_dir=cls.root / 'cache')

    def test_source_k_loop_tails_zero_changed_data_and_aot(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        rng = np.random.default_rng(43)
        for backend in ('c', 'llvm'):
            for k in (0, 3, 19):
                graph = block_graph(k)
                schedule = Schedule(matrix_engine='sme', workspace_reuse=True, state_rotation=True)
                exe = self.compiler.build(graph, schedule=schedule, backend=backend)
                path = self.root / ('bundle-' + backend + '-' + str(k))
                export_bundle(exe, path)
                with patch.object(Compiler, 'build', side_effect=AssertionError('AOT recompiled')):
                    loaded = OperatorBundle(path).load()
                a, b = rng.normal(size=(13, k)).astype('f4'), rng.normal(size=(k, 29)).astype('f4')
                initial = rng.normal(size=(16, 32)).astype('f4')
                owner = np.full(13 * 29 + 32, 12345, 'f4')
                destination = owner[16:-16].reshape(13, 29)
                workspace = np.full(exe.workspace_bytes + 128, 165, 'u1')
                for entry in (exe, loaded):
                    for count in (-1, 0, 1, (k + 7) // 8):
                        wanted = initial.copy()
                        stop = min(k, max(count, 0) * 8)
                        wanted[:13, :29] += a[:, :stop] @ b[:stop]
                        got, = entry(a=a, b=b, destination=destination, initial=initial,
                                     count=np.array(count, 'i4'), workspace=workspace[64:-64])
                        np.testing.assert_allclose(got, wanted, rtol=3e-5, atol=3e-5)
                        np.testing.assert_allclose(destination, wanted[:13, :29], rtol=3e-5, atol=3e-5)
                        np.testing.assert_array_equal(owner[:16], 12345)
                        np.testing.assert_array_equal(owner[-16:], 12345)
                        np.testing.assert_array_equal(workspace[:64], 165)
                        np.testing.assert_array_equal(workspace[-64:], 165)
                        a += np.float32(0.125)

    def test_control_state_and_batched_products(self):
        rng = np.random.default_rng(44)
        for kind in ('for', 'while', 'conditional', 'batched'):
            graph = recurrence_graph(kind)
            for backend in ('c', 'llvm'):
                exe = self.compiler.build(graph, backend=backend,
                    schedule=Schedule(matrix_engine='sme', state_rotation=True, workspace_reuse=True))
                shape = (2, 5, 5) if kind == 'batched' else (5, 5)
                x = rng.normal(size=shape).astype('f4')
                matrix = rng.normal(size=(5, 5)).astype('f4') / 5
                for count in (-1, 0, 1, 2, 5):
                    wanted = x.copy()
                    steps = int(count > 0) if kind == 'conditional' else max(count, 0)
                    for _ in range(steps):
                        wanted = wanted @ matrix
                    got, = exe(x=x, matrix=matrix, count=np.array(count, 'i4'))
                    np.testing.assert_allclose(got, wanted, rtol=3e-5, atol=3e-5)

    def test_default_jit_uses_sme(self):
        a, b = np.ones((13, 19), 'f4'), np.ones((19, 29), 'f4')
        initial, destination = np.zeros((16, 32), 'f4'), np.zeros((13, 29), 'f4')
        for backend in ('c', 'llvm'):
            with jit(tiled_product, compiler=self.compiler, backend=backend) as fn:
                with fn.prepare(a, b, destination, initial, np.array(3, 'i4')) as call:
                    self.assertEqual(call.compiled.schedule.matrix_engine, 'sme')
                    got = call()
                    np.testing.assert_array_equal(got[:13, :29], 19)
                    np.testing.assert_array_equal(destination, 19)


if __name__ == '__main__':
    unittest.main()
