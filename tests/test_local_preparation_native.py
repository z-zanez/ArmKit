"""Run the shared numerical/guard contract on fused private preparation."""
import test_preparation_execution as execution
from functools import partial
from unittest.mock import patch

import numpy as np

from aks import OperatorBundle, Schedule, export_bundle
from aks.shared_launch import lower_shared
from test_preparation import matrix
from test_preparation_overlap_native import values_for
from aks.testing import guarded_empty


class NativeLocalPreparationTests(execution.NativePreparationExecutionTests):
    fuse_private = True

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        candidate = patch('aks.shared_launch.lower_shared', partial(lower_shared, fuse_private=True))
        candidate.start()
        cls.addClassCleanup(candidate.stop)

    def test_broadcast_batch_local_setup_and_mutable_replay(self):
        from test_batch_profile import graph
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            for backend in ('c', 'llvm'):
                for left, right, grid in (((), (2, 3), (0, 0, 16, 0)),
                                          ((2, 3), (), (0, 0, 0, 16))):
                    kernel = graph(dtype, left=left, right=right)
                    schedule = Schedule(matrix_engine='sme', threads=4, task_shape=grid,
                        shared_packing=True, bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                    exe = self.compiler.build(kernel, backend=backend, schedule=schedule, pool=self.pool)
                    self.assertTrue(exe._shared[0].plan.to_dict()['local_preparations'])
                    values = values_for(kernel)
                    workspace = guarded_empty((exe.workspace_bytes,), 'u1')
                    call = exe.prepare_launch(**values, workspace=workspace.array)
                    ready = self.pool.prepare_graph((call,), policy='ready')
                    for replay in (call, ready):
                        values['a'][...] = -values['a']
                        workspace.array.fill(0xCA)
                        replay()
                        np.testing.assert_allclose(call.outputs[0].astype('f4'),
                            kernel.interpret(**values)[0].astype('f4'), rtol=2e-5, atol=2e-5)
                        workspace.check()

    def test_legacy_binary_load_keeps_original_stages_and_matches_fused(self):
        for backend in ('c', 'llvm'):
            kernel = matrix('i8', (33, 35, 19), block=(16, 16, 7))
            schedule = Schedule(matrix_engine='sme', threads=4, task_rows=16, shared_packing=True)
            with patch('aks.shared_launch.lower_shared', partial(lower_shared, fuse_private=False)):
                old = self.compiler.build(kernel, backend=backend, schedule=schedule, pool=self.pool)
            new = self.compiler.build(kernel, backend=backend, schedule=schedule, pool=self.pool)
            self.assertGreater(len(old._shared[1]), len(new._shared[1]))
            path = export_bundle(old, self.root / (backend + '-legacy'))
            with patch('subprocess.run', side_effect=AssertionError('legacy bundle rebuilt')):
                restored = OperatorBundle(path).load(pool=self.pool)
                self.assertEqual(len(restored._shared[1]), len(old._shared[1]))
                values = values_for(kernel)
                a, b = restored.prepare_launch(**values), new.prepare_launch(**values)
                for _ in range(2):
                    values['a'][...] = -values['a']
                    a()
                    b()
                    np.testing.assert_array_equal(a.outputs[0], b.outputs[0])
                    np.testing.assert_allclose(b.outputs[0], kernel.interpret(**values)[0], rtol=2e-5, atol=2e-5)
