"""Cache slabs and worker tasks are independent levels of the same traversal."""
from contextlib import ExitStack, nullcontext
import math
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks.cache_gemm import _task_shape, candidate_schedule
from test_auto_schedule import TARGET
from test_cache_gemm_policy import base, graph, fused


def previous():
    return patch('aks.cache_gemm._task_shape', side_effect=lambda shape, macro, workers: macro)


class CacheTaskBudgetTests(unittest.TestCase):
    def test_word_preparation_parallelism_is_independent(self):
        from aks.shared_launch import lower_shared
        from dataclasses import replace
        for dtype in ('i8','f16','bf16'):
            kernel = graph(256,512,1025,dtype=dtype,epilogue=True)
            schedule = replace(base(dtype,2),tile=(16,64,32),cache_block=(128,128,512),
                               task_shape=(128,256))
            stages = lower_shared(kernel,schedule,TARGET)
            split = [p for p in stages.producers if p.shards > 1]
            self.assertTrue(split)
            self.assertTrue(all(p.shards == 2 for p in split))
            self.assertIn('producer_tasks',stages.plan.to_dict())

    def test_task_bound_alignment_and_small_grid_identity(self):
        for macro in ((32,64),(128,128),(256,128)):
            for workers in (2,4,16,32,64):
                for rows,columns in ((1,2),(4,4),(4,42),(8,168),(31,29),(100,1),(1,100)):
                    shape = (rows*macro[0]-1,columns*macro[1]-1)
                    selected = _task_shape(shape,macro,workers)
                    tasks = math.prod((size+width-1)//width for size,width in zip(shape,selected))
                    self.assertTrue(all(width % grain == 0 for width,grain in zip(selected,macro)))
                    self.assertLessEqual(tasks,8*workers)
                    if rows*columns <= 8*workers:
                        self.assertEqual(selected,macro)
                    else:
                        self.assertGreaterEqual(tasks,workers)

    def test_only_task_geometry_changes(self):
        from dataclasses import replace
        for dtype in ('i8','f16','bf16'):
            for shape in ((512,5376,8192),(1024,21504,8192),(1511,2033,8193),(512,2048,8192)):
                kernel, seed = graph(*shape,dtype=dtype,epilogue=True), base(dtype)
                selected = candidate_schedule(kernel,seed,TARGET,768*1024)
                with previous():
                    old = candidate_schedule(kernel,seed,TARGET,768*1024)
                self.assertEqual(replace(selected,task_shape=old.task_shape),old)
                if shape == (512,2048,8192): self.assertEqual(selected,old)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled LX2 required')
class NativeCacheTaskBudgetTests(unittest.TestCase):
    def test_coarse_default_strides_guards_replay_and_aot(self):
        import numpy as np
        from aks import CpuTopology, bfloat16_dtype, jit, load_function
        from aks.cache_locality import private_l2_bytes
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'cache-task-budget'
        compiler = Compiler(cache_dir=root/'cache')
        cpus = CpuTopology.host().select(2,policy='single-numa'); os.sched_setaffinity(0,cpus)
        rng = np.random.default_rng(25102530)
        with NativePool(2,cpus=cpus,compiler=compiler) as pool:
            cache = private_l2_bytes(pool.target)
            self.assertIsNotNone(cache)
            lanes = pool.target.sme_bits//32
            m,n = 64*lanes-1,32*lanes-3
            for backend in ('llvm','c'):
                for dtype,layout in (('bf16','negative'),('f16','F'),('i8','C')):
                    k = cache//2//((1 if dtype=='i8' else 2)*4*lanes)+33
                    storage = {'bf16':bfloat16_dtype(),'f16':np.float16,'i8':np.int8}[dtype]
                    a = rng.integers(-3,4,(m,k)).astype(storage)
                    b = np.array(rng.integers(-3,4,(k,n)),dtype=storage,order='F' if layout=='F' else 'C')
                    if layout=='negative': a,b = a[:,::-1],b[::-1,::-1]
                    inputs = [guarded_copy(a),guarded_copy(b),guarded_copy(rng.integers(-3,4,n).astype('f4'))]
                    values = [g.array for g in inputs]
                    with ExitStack() as stack:
                        calls, outputs, guards, schedules = [], [], [], []
                        for enabled in (False,True):
                            with nullcontext() if enabled else previous():
                                entry = stack.enter_context(jit(fused,compiler=compiler,pool=pool,backend=backend))
                                compiled = entry.compile(*values)
                            schedules.append(compiled.schedule)
                            output,workspace = guarded_empty((m,n),'f4'),guarded_empty((compiled.workspace_bytes,),'u1')
                            calls.append(stack.enter_context(compiled.prepare(*values,outputs=output.array,workspace=workspace.array)))
                            outputs.append(output.array); guards.extend((output,workspace))
                            if enabled:
                                bundle = compiled.export(root/f'{backend}-{dtype}')
                                with patch.object(Compiler,'__init__',side_effect=AssertionError('AOT compiler')):
                                    loaded = stack.enter_context(load_function(bundle,pool=pool))
                        self.assertNotEqual(schedules[0].task_shape,schedules[1].task_shape)
                        self.assertEqual(schedules[0].cache_block,schedules[1].cache_block)
                        for replay in range(2):
                            if replay: values[0] *= -1
                            for call in calls: call()
                            np.testing.assert_array_equal(outputs[0],outputs[1])
                            np.testing.assert_array_equal(loaded(*values),outputs[1])
                            rows,cols = [0,m//2,m-1],[0,n//2,n-1]
                            ref = values[0][rows].astype('f8') @ values[1][:,cols].astype('f8') + values[2][cols]
                            np.testing.assert_array_equal(outputs[1][np.ix_(rows,cols)],ref)
                            for guard in (*inputs,*guards): guard.check()
                    print('COARSE_DEFAULT_PASS',backend,dtype,layout,k,flush=True)


if __name__ == '__main__': unittest.main()
