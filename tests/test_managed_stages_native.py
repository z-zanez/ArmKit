"""Real fanout/join execution using compiler-owned shared/private branches."""
import ctypes
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import numpy.testing

from aks import Kernel, OperatorBundle, Schedule, export_bundle, input_tensor
from aks.pool import NativePool, PoolError
from aks.runtime import Compiler
from test_preparation import matrix


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native validation required')
class NativeManagedStageTests(unittest.TestCase):
    def test_fanout_join_replay_guards_failure_and_aot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'managed-stages'
            root.mkdir(parents=True)
            compiler = Compiler()
            records = []
            rng = np.random.default_rng(5921)
            with NativePool(2, compiler=compiler) as pool:
                for kind in ('f32', 'i8', 'scaled', 'f16', 'bf16'):
                    graph = matrix('i8' if kind == 'scaled' else kind, (17, 19, 37),
                                   block=(8, 8, 16) if kind == 'scaled' else None)
                    outtype = 'i32' if kind == 'i8' else 'f32'
                    x, y = (input_tensor(name, (17, 19), outtype) for name in ('x', 'y'))
                    join_graph = Kernel('branch_join', x + y)
                    values = {}
                    for node in graph.inputs:
                        owner = np.empty((*node.shape[:-1], node.shape[-1]*2), node.dtype.numpy_name)
                        array = owner[..., ::2]
                        array[:] = rng.integers(-2, 3, array.shape) if node.attr('name') in ('a', 'b') else 0.5
                        values[node.attr('name')] = array
                    for backend in ('c', 'llvm'):
                        base = Schedule(matrix_engine='sme', tile=(16, 32, 32), threads=2,
                            task_shape=(16, 16), shared_packing=True, output_layout='strided', task_policy='static',
                            bf16_mode='sme-standard' if kind == 'bf16' else 'strict')
                        left_exe = compiler.build(graph, schedule=base, backend=backend, pool=pool)
                        join_exe = compiler.build(join_graph, backend=backend,
                            schedule=Schedule(matrix_engine='sve', tile=(1, pool.target.sve_bits//16, 1)))
                        for shared in (False, True):
                            right_exe = compiler.build(graph, schedule=replace(base,
                                shared_packing=shared, task_policy='dynamic'), backend=backend, pool=pool)
                            name = f'{kind}-{backend}-{int(shared)}'
                            bundles = (root / (name+'-left'), root / (name+'-right'), root / (name+'-join'))
                            for exe, path in zip((left_exe, right_exe, join_exe), bundles): export_bundle(exe, path)
                            owners = [np.full((17, 38), -91, 'i4' if kind == 'i8' else 'f4') for _ in range(2)]
                            storage = [np.full(exe.workspace_bytes+128, 0xC3, 'u1') for exe in (left_exe, right_exe)]
                            left = left_exe.prepare_launch(**values, outputs=(owners[0][:, ::2],), workspace=storage[0][64:-64])
                            right = right_exe.prepare_launch(**values, outputs=(owners[1][:, ::2],), workspace=storage[1][64:-64])
                            join = join_exe.prepare(x=left.outputs[0], y=right.outputs[0])
                            for policy in ('static', 'dynamic', 'caller'):
                                for mode in ('ctypes', 'native'):
                                    plan = pool.prepare_stages(((left, right), (), (join,)),
                                        policies=(policy, 'static', 'caller'), dispatch=mode,
                                        buffer_checks='native' if mode == 'native' else 'python')
                                    expected = 6 if shared else 5
                                    self.assertEqual(len(plan._native_stages), expected if policy == 'caller' else 4)
                                    snapshots = {key: array.copy() for key, array in values.items()}
                                    for step in range(3):
                                        values['a'] *= -1
                                        snapshots['a'] *= -1
                                        for workspace in storage: workspace[64:-64].fill(0xA5)
                                        plan()
                                        ref = values['a'].astype('f8') @ values['b'].astype('f8')
                                        if kind == 'scaled': ref *= 0.25
                                        np.testing.assert_array_equal(join.outputs[0], ref*2)
                                        for owner in owners: np.testing.assert_array_equal(owner[:, 1::2], -91)
                                        for workspace in storage:
                                            np.testing.assert_array_equal(workspace[:64], 0xC3)
                                            np.testing.assert_array_equal(workspace[-64:], 0xC3)
                                        for key, snapshot in snapshots.items(): np.testing.assert_array_equal(values[key], snapshot)
                                    with right._guard._claim(), self.assertRaises(RuntimeError): plan()
                                    original_shape = values['a'].shape
                                    values['a'].shape = (original_shape[0], original_shape[1], 1)
                                    with self.assertRaises(ValueError): plan()
                                    values['a'].shape = original_shape
                                    prototype = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
                                        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)
                                    fail = prototype(lambda *_: 61)
                                    original = plan._tasks[0].function
                                    plan._tasks[0].function = ctypes.cast(fail, ctypes.c_void_p).value
                                    join.outputs[0].fill(-99)
                                    try:
                                        with self.assertRaises(PoolError): plan()
                                        np.testing.assert_array_equal(join.outputs[0], -99)
                                    finally: plan._tasks[0].function = original
                                    plan()
                                    np.testing.assert_array_equal(join.outputs[0], ref*2)
                                    self.assertEqual(pool._borrowed, 0)
                                    self.assertTrue(all(not lock.locked() for lock in plan._claim_locks))
                                    records.append(dict(name=name, kind=kind, backend=backend, shared=shared,
                                        policy=policy, mode=mode, replays=3, stages=len(plan._native_stages),
                                        guards=True, failure_barrier=True, recovery=True))
                            # Reconstruct the branch plan from relocated-capable bundles
                            # without invoking a compiler; inputs use fresh addresses.
                            fresh = {key: array.copy() for key, array in values.items()}
                            with patch('subprocess.run', side_effect=AssertionError('AOT branch compiled')):
                                loaded = [OperatorBundle(path).load(pool=pool) for path in bundles[:2]]
                                tail_exe = OperatorBundle(bundles[2]).load()
                                calls = [exe.prepare_launch(**fresh) for exe in loaded]
                                tail = tail_exe.prepare(x=calls[0].outputs[0], y=calls[1].outputs[0])
                                restored = pool.prepare_stages((calls, (tail,)))
                                restored()
                            np.testing.assert_array_equal(tail.outputs[0], ref*2)
                            print('MANAGED_STAGES_CASE_PASS', name, flush=True)
            with self.assertRaises(RuntimeError): plan()
            (root/'results.json').write_text(json.dumps(dict(cases=records, aot_plans=20,
                scope='explicit-managed-branches', release_accepted=False), indent=2)+'\n')


if __name__ == '__main__': unittest.main()
