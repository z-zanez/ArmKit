"""Cache schedule selection uses resource classes, not measured shape tables."""
from dataclasses import replace
from contextlib import ExitStack, nullcontext
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, input_tensor
from aks.cache_gemm import candidate_schedule, select_schedule
from test_auto_schedule import TARGET


def graph(m, n, k, dtype='bf16', epilogue=False):
    dot = input_tensor('a', (m, k), dtype) @ input_tensor('b', (k, n), dtype)
    output = dot.cast('f32') if dtype == 'i8' and epilogue else dot
    if epilogue:
        output = output + input_tensor('bias', (n,))
    return Kernel('cache_policy_gemm', output)


def base(dtype='bf16', workers=32):
    return Schedule(matrix_engine='sme', tile=(32, 32, 32), threads=workers,
                    shared_packing=True, task_shape=(128, 256), task_policy='static',
                    bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')


class CacheGemmPolicyTests(unittest.TestCase):
    def test_serial_half_uses_explicit_cache_without_host_queries(self):
        from aks.auto_schedule import _default_serial_preparation
        kernel = graph(256,256,1024,dtype='f16')
        original = Schedule(matrix_engine='sme',tile=(32,32,32))
        compiler = SimpleNamespace(inspect=lambda *a, **k: SimpleNamespace(workspace_bytes=1))
        with patch('aks.cache_locality.private_l2_bytes',return_value=768*1024):
            live = _default_serial_preparation(kernel,original,compiler=compiler,target=TARGET,backend='llvm')
        with patch('aks.cache_locality.private_l2_bytes',side_effect=AssertionError('offline host query')):
            offline = _default_serial_preparation(kernel,original,compiler=compiler,target=TARGET,
                backend='llvm',cache_bytes=768*1024,allow_host_queries=False)
            unknown = _default_serial_preparation(kernel,original,compiler=compiler,target=TARGET,
                backend='llvm',allow_host_queries=False)
        self.assertTrue(live.tile_group)
        self.assertEqual(live,offline)
        self.assertFalse(unknown.tile_group)

    def test_explicit_cache_keeps_offline_and_live_plans_equal(self):
        from aks import ExecutionResources
        from aks.compiler_pipeline import plan_source
        kernel, original = graph(512,2048,8192), base()
        compiler = SimpleNamespace(inspect=lambda *a, **k: SimpleNamespace(workspace_bytes=1))
        serial = original.child_schedule()
        with patch('aks.auto_schedule._default_schedule', return_value=serial), \
             patch('aks.parallel_reduction.default_reduction_plan', return_value=None), \
             patch('aks.auto_schedule._parallel_schedule', return_value=original), \
             patch('aks.auto_schedule._without_empty_preparation', return_value=original):
            with patch('aks.cache_locality.private_l2_bytes',return_value=768*1024):
                live,_=plan_source(kernel,compiler,TARGET,'llvm',None,workers=32)
            with patch('aks.cache_locality.private_l2_bytes',side_effect=AssertionError('offline host query')):
                offline,_=plan_source(kernel,compiler,TARGET,'llvm',None,workers=32,
                    resources=ExecutionResources(TARGET,32,768*1024))
                unknown,_=plan_source(kernel,compiler,TARGET,'llvm',None,workers=32,
                    resources=ExecutionResources(TARGET,32,None))
            self.assertTrue(live.cache_block)
            self.assertEqual(live,offline)
            self.assertFalse(unknown.cache_block)

    def test_default_hook_and_offline_query_boundary(self):
        from aks.auto_schedule import _default_parallel_schedule
        from aks.jit import _plan_source
        kernel, original = graph(512,2048,8192), base()
        compiler = SimpleNamespace(inspect=lambda *a, **k: SimpleNamespace(workspace_bytes=1))
        with patch('aks.auto_schedule._parallel_schedule', return_value=original), \
             patch('aks.auto_schedule._without_empty_preparation', return_value=original), \
             patch('aks.cache_locality.private_l2_bytes', return_value=768*1024) as query:
            self.assertEqual(_default_parallel_schedule(kernel, original, compiler=compiler,
                target=TARGET, backend='llvm', workers=32, allow_host_queries=False), original)
            query.assert_not_called()
            native = _default_parallel_schedule(kernel, original, compiler=compiler,
                target=TARGET, backend='llvm', workers=32)
            self.assertTrue(native.cache_block)
            query.assert_called_once()
        with patch('aks.cache_gemm.select_schedule', side_effect=AssertionError('explicit schedule changed')):
            self.assertEqual(_plan_source(kernel, compiler, TARGET, 'llvm', original, workers=32),
                             (original, None))

    def test_resource_classes_and_cache_budget(self):
        for dtype in ('i8', 'f16', 'bf16'):
            for shape in ((512, 2048, 8192), (1024, 1024, 8192), (768, 1536, 8193)):
                for cache in (512*1024, 768*1024, 1024*1024):
                    original = base(dtype)
                    selected = candidate_schedule(graph(*shape, dtype=dtype, epilogue=True), original, TARGET, cache)
                    size = 1 if dtype == 'i8' else 2
                    if size * shape[2] * sum(original.task_shape) <= cache//2:
                        self.assertEqual(selected, original)
                        continue
                    self.assertNotEqual(selected, original)
                    mc, nc, kc = selected.cache_block
                    self.assertLessEqual(size * kc * (mc + nc) + 4*mc*nc, cache//2)
                    coarse = dtype == 'i8' and size * shape[2] * sum(original.tile[:2]) <= cache//2
                    expected = tuple((v+g-1)//g*g for v,g in zip(original.task_shape,(mc,nc))) if coarse else (mc,nc)
                    self.assertEqual(selected.task_shape, expected)
                    self.assertEqual(selected.bf16_mode, original.bf16_mode)
                    self.assertEqual(selected.math_mode, original.math_mode)
                    self.assertEqual(kc % selected.tile[2], 0)

    def test_small_irregular_unknown_and_explicit_paths_keep_policy(self):
        original = base()
        for shape in ((512, 512, 256), (257, 1025, 8192), (32, 8192, 8192), (128, 128, 8192)):
            self.assertEqual(candidate_schedule(graph(*shape), original, TARGET, 768*1024), original)
        kernel = graph(512, 2048, 8192)
        for cache in (None, 0, 4096):
            self.assertEqual(candidate_schedule(kernel, original, TARGET, cache), original)
        for changed in (replace(original, shared_packing=False),
                        Schedule(matrix_engine='sme', bf16_mode='sme-standard'),
                        replace(original, cache_block=(128,128,512)),
                        replace(original, bf16_mode='strict'), replace(original, panel_columns=128)):
            self.assertEqual(candidate_schedule(kernel, changed, TARGET, 768*1024), changed)

    def test_legality_workspace_and_errors(self):
        kernel, original = graph(512, 2048, 8192), base()
        compiler = SimpleNamespace(inspect=lambda *a, **k: SimpleNamespace(workspace_bytes=1))
        with patch('aks.cache_locality.private_l2_bytes', return_value=768*1024):
            self.assertNotEqual(select_schedule(kernel, original, compiler=compiler, target=TARGET, backend='llvm'), original)
            for error in (ValueError('unsupported'), NotImplementedError('unsupported')):
                with patch.object(compiler, 'inspect', side_effect=error):
                    self.assertEqual(select_schedule(kernel, original, compiler=compiler, target=TARGET, backend='llvm'), original)
            with patch.object(compiler, 'inspect', return_value=SimpleNamespace(workspace_bytes=(1<<30)+1)):
                self.assertEqual(select_schedule(kernel, original, compiler=compiler, target=TARGET, backend='llvm'), original)
            with patch.object(compiler, 'inspect', side_effect=RuntimeError('bug')):
                with self.assertRaises(RuntimeError):
                    select_schedule(kernel, original, compiler=compiler, target=TARGET, backend='llvm')


def fused(a, b, bias):
    return (a @ b).cast('f32') + bias


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled LX2 required')
class NativeCacheGemmPolicyTests(unittest.TestCase):
    def test_default_source_strides_guards_fresh_inputs_and_aot(self):
        import numpy as np
        from aks import CpuTopology, bfloat16_dtype, jit, load_function
        from aks.cache_locality import private_l2_bytes
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'default-cache'
        compiler = Compiler(cache_dir=root/'cache')
        cpus = CpuTopology.host().select(4,policy='single-numa')
        os.sched_setaffinity(0,cpus)
        rng = np.random.default_rng(25102525)
        with NativePool(4,cpus=cpus,compiler=compiler) as pool:
            cache = private_l2_bytes(pool.target)
            self.assertIsNotNone(cache)
            lanes = pool.target.sme_bits//32
            m = n = 16*lanes
            for backend in ('llvm','c'):
                for dtype,layout in (('bf16','negative'),('f16','F'),('i8','C')):
                    itemsize = 1 if dtype == 'i8' else 2
                    k = cache//2//(itemsize*4*lanes)+33
                    storage = {'bf16':bfloat16_dtype(),'f16':np.float16,'i8':np.int8}[dtype]
                    a = rng.integers(-3,4,(m,k)).astype(storage)
                    b = np.array(rng.integers(-3,4,(k,n)),dtype=storage,order='F' if layout=='F' else 'C')
                    if layout == 'negative': a,b = a[:,::-1],b[::-1,::-1]
                    inputs = [guarded_copy(a),guarded_copy(b),guarded_copy(rng.integers(-3,4,n).astype('f4'))]
                    values = [g.array for g in inputs]
                    with ExitStack() as stack:
                        calls, outputs, guards = [], [], []
                        for enabled in (False,True,'resources'):
                            with nullcontext() if enabled else patch('aks.cache_gemm.select_schedule',
                                    side_effect=lambda kernel,schedule,**kw:schedule):
                                from aks import ExecutionResources
                                options = (dict(resources=ExecutionResources(pool.target,4,cache))
                                           if enabled == 'resources' else {})
                                entry = stack.enter_context(jit(fused,compiler=compiler,pool=pool,backend=backend,**options))
                                compiled = entry.compile(*values)
                            self.assertEqual(bool(compiled.schedule.cache_block), bool(enabled))
                            if enabled == 'resources':
                                self.assertEqual(compiled.schedule, host_schedule)
                                from aks import TensorType
                                with jit(fused,compiler=compiler,backend=backend,
                                         resources=ExecutionResources(pool.target,4,cache)) as offline:
                                    with patch('aks.cache_locality._private_l2_for_affinity',side_effect=AssertionError('offline cache query')):
                                        artifact=offline.compile_artifact(TensorType(values[0].shape,dtype),
                                            TensorType(values[1].shape,dtype),TensorType(values[2].shape,'f32'))
                                    self.assertEqual(artifact.schedule,compiled.schedule)
                            elif enabled:
                                host_schedule=compiled.schedule
                            output = guarded_empty((m,n),'f4')
                            workspace = guarded_empty((compiled.workspace_bytes,),'u1')
                            calls.append(stack.enter_context(compiled.prepare(*values,outputs=output.array,workspace=workspace.array)))
                            outputs.append(output.array); guards.extend((output,workspace))
                            if enabled:
                                bundle = compiled.export(root/f'{backend}-{dtype}-{enabled}')
                                with patch.object(Compiler,'__init__',side_effect=AssertionError('AOT compiler')):
                                    loaded = stack.enter_context(load_function(bundle,pool=pool))
                        for replay in range(2):
                            if replay: values[0] *= -1
                            for call in calls: call()
                            np.testing.assert_array_equal(outputs[0],outputs[1])
                            np.testing.assert_array_equal(outputs[1],outputs[2])
                            np.testing.assert_array_equal(loaded(*values),outputs[1])
                            rows,cols = [0,m//2,m-1],[0,n//2,n-1]
                            ref = values[0][rows].astype('f8') @ values[1][:,cols].astype('f8') + values[2][cols]
                            np.testing.assert_array_equal(outputs[1][np.ix_(rows,cols)],ref)
                            for guard in (*inputs,*guards): guard.check()
                    print('DEFAULT_CACHE_PASS',backend,dtype,layout,k,flush=True)


if __name__ == '__main__':
    unittest.main()
