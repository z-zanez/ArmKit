from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.pool import NativePool, PoolError, _Result


class StageTests(unittest.TestCase):
    def setUp(self):
        from test_sequence import SequenceTests
        fixture = SequenceTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.pool, self.call = fixture.pool, fixture.call
        self.dispatches = []
        run = self.pool._handle.aks_pool_run
        def stages(pointer, descriptors, count, output):
            self.dispatches.append(tuple((s.count, s.policy) for s in descriptors))
            result = ctypes.cast(output, ctypes.POINTER(_Result)).contents
            result.completed, result.failed_task, result.task_status = 0, (1 << 64) - 1, 0
            offset = 0
            for stage in descriptors:
                current = _Result()
                status = run(pointer, stage.tasks, stage.count, stage.policy, ctypes.byref(current))
                result.completed += current.completed
                if status:
                    result.failed_task, result.task_status = offset + current.failed_task, current.task_status
                    return status
                offset += stage.count
            return 0
        self.pool._handle.aks_pool_run_stages = stages

    def test_dependencies_and_fixed_descriptors(self):
        x, y, z = [np.arange(16, dtype=np.float32) for _ in range(3)]
        first = self.call(x, y, lambda a, b: np.add(a, 1, out=b))
        second = self.call(y, z, lambda a, b: np.multiply(a, 3, out=b))
        plan = self.pool.prepare_stages([[first], [], [second]], policies=['dynamic', 'static', 'caller'])
        for step in range(3):
            x[:] = step
            self.assertIs(plan(), plan.outputs)
            np.testing.assert_array_equal(z, (step + 1) * 3)
        self.assertEqual(self.dispatches, [((1, 1), (0, 0), (1, 2))] * 3)
        self.assertEqual(plan.stages, ((first,), (), (second,)))
        self.assertEqual(plan.policies, ('dynamic', 'static', 'caller'))
        for name in ('stages', 'policies'):
            with self.assertRaises(AttributeError): setattr(plan, name, ())
        with self.assertRaises(TypeError): plan(policy='caller')

    def test_stage_alias_rules_and_workspace_reuse(self):
        x, y, z = [np.ones(8, np.float32) for _ in range(3)]
        scratch = np.empty(32, np.uint8)
        first = self.call(x, y, lambda a, b: np.add(a, 1, out=b), scratch)
        second = self.call(y, z, lambda a, b: np.add(a, 1, out=b), scratch)
        with self.assertRaises(ValueError): self.pool.prepare_stages([[first, second]])
        self.pool.prepare_stages([[first], [second]])()
        np.testing.assert_array_equal(z, 3)
        self.pool.prepare_stages([[first, second]], policies=['caller'])()
        bad = self.call(x, y, lambda *_: None, z.view(np.uint8))
        with self.assertRaisesRegex(ValueError, 'workspace'):
            self.pool.prepare_stages([[bad], [second]])
        with self.assertRaises(ValueError): self.pool.prepare_stages([[first, first]])
        self.pool.prepare_stages([[first], [first]])()

    def test_validation_and_empty_plans(self):
        self.assertEqual(self.pool.prepare_stages([])(), ())
        self.assertEqual(self.pool.prepare_stages([[], []])(), ())
        with self.assertRaisesRegex(ValueError, 'one policy'):
            self.pool.prepare_stages([[]], policies=[])
        with self.assertRaises(ValueError): self.pool.prepare_stages([[]], policies=['unknown'])
        with self.assertRaises(TypeError): self.pool.prepare_stages([[object()]])

    def test_metadata_claims_and_failure_offset(self):
        x = np.ones(8, np.float32)
        first = self.call(x, x, lambda a, b: np.add(a, 1, out=b))
        fail = self.call(x, x, lambda *_: 23)
        plan = self.pool.prepare_stages([[first], [], [first, fail], [first]],
                                       policies=['static', 'dynamic', 'caller', 'static'])
        with first._claim():
            with self.assertRaises(RuntimeError): plan()
        x.shape = (2, 4)
        with self.assertRaisesRegex(ValueError, 'metadata'): plan()
        x.shape = (8,)
        self.assertEqual(self.dispatches, [])
        with self.assertRaises(PoolError) as error: plan()
        self.assertEqual((error.exception.completed, error.exception.failed_task, error.exception.task_status), (2, 2, 23))
        np.testing.assert_array_equal(x, 3)
        self.assertTrue(all(not lock.locked() for lock in plan._claim_locks))
        self.pool.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'): plan()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native environment')
class NativeStageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.compiler = Compiler(cache_dir=cls.temp.name)
        cls.pool = NativePool(2, compiler=cls.compiler)

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()
        cls.temp.cleanup()

    def test_fanout_join_repeated_calls_and_concurrent_plans(self):
        x, y = input_tensor('x', (17,)), input_tensor('y', (17,))
        for backend in ('llvm', 'c'):
            add = self.compiler.build(Kernel('stage_add', x + 1), backend=backend)
            multiply = self.compiler.build(Kernel('stage_mul', x * 2), backend=backend)
            merge = self.compiler.build(Kernel('stage_join', x + y), backend=backend)
            plans = []
            for index in range(8):
                data = np.full(17, index, np.float32)[::-1]
                left, right = add.prepare(x=data), multiply.prepare(x=data)
                join = merge.prepare(x=left.outputs[0], y=right.outputs[0])
                inplace = add.prepare(x=join.outputs[0], outputs=join.outputs)
                plans.append(self.pool.prepare_stages([[left, right], [join], [inplace, inplace]],
                    policies=['static' if index % 2 else 'dynamic', 'dynamic', 'caller']))
            def run(index):
                for _ in range(5):
                    result = plans[index]()[-1][0]
                    np.testing.assert_array_equal(result, index * 3 + 3)
            with ThreadPoolExecutor(max_workers=4) as executor:
                list(executor.map(run, range(8)))

    @unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires SVE/SME')
    def test_mixed_sme_sve_stages_restore_caller_state(self):
        libc = ctypes.CDLL(None)
        libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
        libc.prctl.restype = ctypes.c_int
        original = [libc.prctl(get, 0, 0, 0, 0) for get in (51, 64)]
        for backend in ('llvm', 'c'):
            a, b = input_tensor('a', (17, 13)), input_tensor('b', (13, 19))
            x = input_tensor('x', (17, 19))
            mm = self.compiler.build(Kernel('stage_mm', a @ b), backend=backend,
                schedule=Schedule(matrix_engine='sme', tile=(16, 32, 32)))
            vector = self.compiler.build(Kernel('stage_scale', x * 2), backend=backend,
                schedule=Schedule(matrix_engine='sve', tile=(1, self.pool.target.sve_bits // 16, 1)))
            av = np.arange(221, dtype=np.float32).reshape(17, 13) / 100
            bv = np.arange(247, dtype=np.float32).reshape(13, 19) / 100
            first, other = mm.prepare(a=av, b=bv), mm.prepare(a=av, b=bv)
            second = vector.prepare(x=first.outputs[0])
            third = vector.prepare(x=second.outputs[0])
            plan = self.pool.prepare_stages([[first, other], [second], [third]],
                                           policies=['dynamic', 'caller', 'static'])
            affinity, changed = os.sched_getaffinity(0), []
            try:
                for value, set_op in zip(original, (50, 63)):
                    length = 16 if value & 65535 != 16 else 32
                    changed.append(libc.prctl(set_op, length | (1 << 17), 0, 0, 0))
                    self.assertEqual(changed[-1] & 65535, length)
                plan()
                self.assertEqual([libc.prctl(get, 0, 0, 0, 0) for get in (51, 64)], changed)
                self.assertEqual(os.sched_getaffinity(0), affinity)
            finally:
                for value, set_op in zip(original, (50, 63)):
                    self.assertEqual(libc.prctl(set_op, value, 0, 0, 0), value)
            np.testing.assert_allclose(third.outputs[0], (av.astype(np.float64) @ bv.astype(np.float64)) * 4, rtol=1e-5)

    def test_native_stage_contract_probe(self):
        self.run_probe('stages_probe.cpp', 'STAGES_PROBE_PASS')

    def test_native_worker_chain_contract_probe(self):
        self.run_probe('stage_chain_probe.cpp', 'STAGE_CHAIN_PROBE_PASS')

    def run_probe(self, filename, marker):
        import aks.pool as module
        source = Path(__file__).with_name(filename)
        binary = self.compiler.cache / source.stem
        native = Path(module.__file__).parent / 'native'
        command = [self.compiler.identity['compiler'], *self.compiler.toolchain.flags,
            '-std=c++17', '-pthread', '-I' + str(native), str(source), str(self.pool.library),
            '-lstdc++', '-Wl,-rpath,' + str(self.pool.library.parent), '-o', str(binary)]
        gcc = os.environ.get('AKS_GCC_ROOT')
        if gcc: command.append('-Wl,-rpath,' + str(Path(gcc) / 'lib64'))
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
        result = subprocess.run([str(binary)], check=True, capture_output=True, text=True, timeout=45)
        print(result.stdout, end='')
        self.assertIn(marker, result.stdout)


if __name__ == '__main__': unittest.main()
