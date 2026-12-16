"""Bounded selection contracts; host JIT is not native Arm qualification."""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, kernel
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower
from aks.partition import partition
from test_indexed_reductions import cases
from test_ordering import assert_results, reference
from test_ordering_llvm import execute_host


@kernel
def branch_topk(x, flag):
    if flag:
        values, indices = x.topk(3)
    else:
        values, indices = x.topk(3, largest=False)
    return values, indices


def instructions(body):
    for item in body:
        yield item
        yield from instructions(item.body)


class StreamingTopkTests(unittest.TestCase):
    def test_schedule_contract_and_graph_validation(self):
        self.assertNotIn('selection_block', Schedule().to_dict())
        for block in (1, 2, 16, 1024, 2**30):
            schedule = Schedule(selection_block=block, threads=2)
            self.assertEqual(schedule.to_dict()['selection_block'], block)
            self.assertEqual(schedule.child_schedule().selection_block, block)
        for block in (-1, 3, True, 1.0, 2**31):
            with self.assertRaises(ValueError): Schedule(selection_block=block)
        with self.assertRaises(ValueError): Schedule(matrix_engine='sme', selection_block=4)
        x = input_tensor('x', (3, 17))
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        for engine in ('scalar', 'sve'):
            schedule = (Schedule(selection_block=2) if engine == 'scalar' else
                        Schedule(matrix_engine='sve', tile=(1, 16, 1), selection_block=2))
            def build(graph):
                return lower(graph, schedule) if engine == 'scalar' else lower_sve(graph, schedule, target)
            for graph in (Kernel('plain', x + 1), Kernel('sort', x.sort())):
                with self.assertRaisesRegex(ValueError, 'requires a topk'): build(graph)
            with self.assertRaisesRegex(ValueError, 'at least every topk'):
                build(Kernel('large_k', x.topk(3)))
            self.assertEqual(build(Kernel('empty', x.topk(0))).workspace_bytes, 0)

    def test_bounded_scratch_and_shared_network(self):
        sizes = []
        for n in (257, 4097):
            x = input_tensor('x', (3, n))
            graph = Kernel('select', x.topk(3))
            stream = lower(graph, Schedule(selection_block=4, workspace_reuse=True))
            full = lower(graph, Schedule(workspace_reuse=True))
            sizes.append(stream.workspace_bytes)
            self.assertLess(stream.workspace_bytes, full.workspace_bytes)
            stages = [i for i in instructions(stream.body) if 'ordering_stage' in i.attrs]
            blocks = [i for i in instructions(stream.body) if 'selection_block' in i.attrs]
            self.assertEqual(len(stages), 6)
            self.assertEqual(len(blocks), 1)
            self.assertEqual(blocks[0].attrs['extent'], (n + 3) // 4)
            only = lower(Kernel('values', x.topk(3)[0]), Schedule(selection_block=4))
            self.assertEqual(sum('ordering_stage' in i.attrs for i in instructions(only.body)), 6)
        self.assertEqual(*sizes)

    def test_parallel_partition_and_both_emitters(self):
        values = cases('f32', (7, 19))
        x = input_tensor('x', values.shape)
        for axis in (0, 1):
            graph = Kernel('select', x.topk(3, axis))
            schedule = Schedule(selection_block=4, threads=2, task_rows=3, task_axis=1-axis)
            plan = partition(graph, schedule)
            parts = [t.kernel.interpret(**t.bind({'x': values})) for t in plan.tasks]
            actual = tuple(np.concatenate([p[i] for p in parts], axis=1-axis) for i in (0, 1))
            assert_results(self, actual, reference(values, axis, 3, True))
            program = lower(graph, schedule.child_schedule())
            for emitter in (CEmitter, LLVMEmitter):
                self.assertNotIn('qsort', emitter().emit(program))
        for bits in (128, 384, 512):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            for block in (1, 4, 16):
                program = lower_sve(Kernel('select', x.topk(min(3, block))), Schedule(
                    matrix_engine='sve', tile=(1, bits // 32, 1), selection_block=block), target)
                for emitter in (VectorCEmitter, VectorLLVMEmitter):
                    self.assertNotIn('qsort', emitter().emit(program))


@unittest.skipUnless(importlib.util.find_spec('llvmlite'), 'optional LLVM verifier not installed')
class StreamingTopkLLVMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from llvmlite import binding as llvm
        cls.llvm = llvm
        llvm.initialize_all_targets()
        llvm.initialize_all_asmprinters()

    def test_host_types_strides_axes_ties_and_nan(self):
        for dtype in ('bf16', 'f32', 'f64', 'i8', 'u8', 'i32'):
            values = cases(dtype, (7, 19))
            x = input_tensor('x', values.shape, dtype)
            for axis in (0, 1):
                for descending in (False, True):
                    graph = Kernel('select', x.topk(3, axis, largest=descending))
                    for reuse in (False, True):
                        schedule = Schedule(selection_block=4, workspace_reuse=reuse)
                        for array in (values, values[::-1, ::-1], np.broadcast_to(values[3], values.shape)):
                            expected = reference(array, axis, 3, descending)
                            assert_results(self, execute_host(self.llvm, graph, {'x': array}, expected, schedule), expected)

    def test_host_block_sizes_empty_higher_rank_and_nested(self):
        rng = np.random.default_rng(491)
        for n, block in ((0, 1), (1, 1), (3, 1), (3, 8), (17, 2), (33, 4), (65, 16), (129, 32)):
            values = rng.integers(-3, 4, (2, 3, n)).astype('f4')
            if n:
                values[0, 0, -1] = np.nan
                values[1, 0, ::max(1, block)] = np.nan
            x = input_tensor('x', values.shape)
            for count in sorted({0, min(n, block), min(n, block, 3)}):
                for descending in (False, True):
                    graph = Kernel('select', x.topk(count, largest=descending))
                    expected = reference(values, 2, count, descending)
                    schedule = Schedule(selection_block=block, workspace_reuse=True)
                    assert_results(self, execute_host(self.llvm, graph, {'x': values}, expected, schedule), expected)
        values = cases('f32', (7, 19))
        x = input_tensor('x', values.shape)
        graph = Kernel('mixed', (*x.topk(3), *x.sort(), *x.topk(3)[1].topk(2, largest=False)))
        first = reference(values, 1, 3, True)
        expected = (*first, *reference(values, 1), *reference(first[1], 1, 2, False))
        assert_results(self, execute_host(self.llvm, graph, {'x': values}, expected,
                                         Schedule(selection_block=4, workspace_reuse=True)), expected)
        flag = input_tensor('flag', (), 'bool')
        for choice in (False, True):
            expected = reference(values, 1, 3, choice)
            actual = execute_host(self.llvm, branch_topk.trace(x, flag),
                                  {'x': values, 'flag': np.array(choice)}, expected,
                                  Schedule(selection_block=4, workspace_reuse=True))
            assert_results(self, actual, expected)

    def test_sve_object_types_short_blocks_and_nondividing_lanes(self):
        machine = self.llvm.Target.from_triple('aarch64-linux-gnu').create_target_machine(features='+sve')
        for bits in (128, 384, 512):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            for dtype in ('f16', 'bf16', 'f32', 'i8', 'u8', 'i32'):
                for block in (1, 4, 16):
                    x = input_tensor('x', (3, 35), dtype)
                    graph = Kernel('select', x.topk(min(3, block)))
                    program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(1, bits // 32, 1),
                        selection_block=block, workspace_reuse=True), target)
                    module = self.llvm.parse_assembly(VectorLLVMEmitter().emit(program))
                    module.verify()
                    module.triple = 'aarch64-linux-gnu'
                    module.data_layout = str(machine.target_data)
                    self.assertTrue(machine.emit_object(module).startswith(b'\x7fELF'))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm selection job required')
class NativeStreamingTopkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'streaming-topk'
        cls.compiler = Compiler(cache_dir=cls.root / 'kernels')
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_native_types_blocks_strides_and_guards(self):
        from aks.pool import NativePool
        from aks import CpuTopology
        cpus = CpuTopology.host().select(1)
        with NativePool(1, cpus=cpus, compiler=self.compiler) as pool:
            for dtype in ('f16', 'bf16', 'f32', 'f64', 'i8', 'u8', 'i32'):
                values = cases(dtype, (7, 35))
                x = input_tensor('x', values.shape, dtype)
                for engine in ('scalar', 'sve') if dtype != 'f64' else ('scalar',):
                    for block, axis, descending in ((1, 1, True), (4, 0, False), (16, 1, True)):
                        count = min(3, block)
                        graph = Kernel('select', x.topk(count, axis, largest=descending))
                        for backend in ('llvm', 'c'):
                            for reuse in (False, True):
                                schedule = Schedule(selection_block=block, workspace_reuse=reuse) if engine == 'scalar' else Schedule(
                                    matrix_engine='sve', tile=(1, self.target.sve_bits // 32, 1),
                                    selection_block=block, workspace_reuse=reuse)
                                exe = self.compiler.build(graph, schedule=schedule, backend=backend)
                                workspace = np.full(exe.workspace_bytes + 128, 0xA5, 'u1')
                                for array in (values, values[::-1, ::-1], np.broadcast_to(values[3], values.shape)):
                                    actual = exe(x=array, workspace=workspace[64:-64])
                                    assert_results(self, actual, reference(array, axis, count, descending))
                                    np.testing.assert_array_equal(workspace[:64], 0xA5)
                                    np.testing.assert_array_equal(workspace[-64:], 0xA5)

    def test_native_parallel_aot_and_composition(self):
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        from unittest.mock import patch
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=self.compiler) as pool:
            for n, block in ((0, 1), (1, 1), (3, 8), (17, 2), (35, 4), (67, 16)):
                count = min(n, block, 3)
                values = np.random.default_rng(n).integers(-3, 4, (3, n)).astype('f4')
                x = input_tensor('x', values.shape)
                graph = Kernel('select', x.topk(count))
                for backend in ('llvm', 'c'):
                    schedule = Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits // 32, 1),
                        selection_block=block, threads=2, task_rows=2, workspace_reuse=True)
                    exe = self.compiler.build(graph, schedule=schedule, backend=backend, pool=pool)
                    bundle = export_bundle(exe, self.root / f'aot-{n}-{backend}')
                    with patch('aks.runtime.Compiler.build', side_effect=AssertionError('no AOT compilation')):
                        loaded = OperatorBundle(bundle).load(pool=pool)
                        launch = loaded.prepare_launch(x=values)
                        for factor in (1, -2):
                            values *= factor
                            assert_results(self, launch(), reference(values, 1, count, True))
            values = cases('f32', (7, 19))
            x, flag = input_tensor('x', values.shape), input_tensor('flag', (), 'bool')
            first = reference(values, 1, 3, True)
            mixed = Kernel('mixed', (*x.topk(3), *x.sort(), *x.topk(3)[1].topk(2, largest=False)))
            expected = (*first, *reference(values, 1), *reference(first[1], 1, 2, False))
            schedule = Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits // 32, 1),
                                selection_block=4, workspace_reuse=True)
            for backend in ('llvm', 'c'):
                exe = self.compiler.build(mixed, schedule=schedule, backend=backend)
                assert_results(self, exe(x=values), expected)
                exe = self.compiler.build(branch_topk.trace(x, flag), schedule=schedule, backend=backend)
                for choice in (False, True):
                    assert_results(self, exe(x=values, flag=np.array(choice)), reference(values, 1, 3, choice))


if __name__ == '__main__': unittest.main()
