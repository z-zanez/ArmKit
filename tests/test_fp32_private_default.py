"""Default plain FP32 packing ownership; explicit and other contracts stay fixed."""
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, jit, load_function
from aks.auto_schedule import _default_parallel_schedule, _default_schedule
from aks.jit import _plan_source
from test_auto_schedule import TARGET, offline_compiler


def product(a, b):
    return a @ b


def graph(shape=(257,511,129), dtype='f32'):
    m, n, k = shape
    return Kernel('private_default', product(input_tensor('a',(m,k),dtype),
                                             input_tensor('b',(k,n),dtype)))


class PrivateDefaultTests(unittest.TestCase):
    def test_plain_fp32_prefers_private_without_changing_numerics(self):
        compiler = offline_compiler()
        for backend in ('llvm','c'):
            for shape in ((257,511,129),(512,512,512),(1024,1024,1024),(2048,256,1024)):
                kernel = graph(shape)
                original = kernel.to_json()
                base = _default_schedule(kernel,compiler=compiler,target=TARGET,backend=backend)
                selected = _default_parallel_schedule(kernel,base,compiler=compiler,
                    target=TARGET,backend=backend,workers=32)
                self.assertEqual(selected.threads,32)
                self.assertFalse(selected.shared_packing)
                self.assertEqual(replace(selected,threads=1,task_shape=(),task_policy=base.task_policy),base)
                self.assertEqual(kernel.to_json(),original)
                compiler.inspect(kernel,schedule=selected,target=TARGET,backend=backend)

    def test_private_resource_or_legality_failure_falls_back_to_shared(self):
        compiler = offline_compiler()
        kernel = graph()
        base = _default_schedule(kernel,compiler=compiler,target=TARGET,backend='llvm')
        inspect = compiler.inspect
        for failure in ('unsupported','capacity'):
            def constrained(kernel, *, schedule, **kwargs):
                if not schedule.shared_packing:
                    if failure == 'unsupported':
                        raise NotImplementedError('private preparation unavailable')
                    return SimpleNamespace(workspace_bytes=(1 << 30)+1)
                return inspect(kernel,schedule=schedule,**kwargs)
            with self.subTest(failure=failure), patch.object(compiler,'inspect',side_effect=constrained):
                selected = _default_parallel_schedule(kernel,base,compiler=compiler,
                    target=TARGET,backend='llvm',workers=32)
                self.assertTrue(selected.shared_packing)
                self.assertEqual(selected.threads,32)

    def test_small_empty_and_explicit_schedules_stay_unchanged(self):
        compiler = offline_compiler()
        for backend in ('llvm','c'):
            for shape in ((16,16,16),(63,65,31),(128,128,128),(0,64,32),(64,64,0)):
                kernel = graph(shape)
                serial, _ = _plan_source(kernel,compiler,TARGET,backend,None)
                selected, _ = _plan_source(kernel,compiler,TARGET,backend,None,workers=32)
                self.assertEqual(selected,serial)
            explicit = Schedule(matrix_engine='sme',tile=(16,64,32),threads=4,
                                task_shape=(80,128),shared_packing=True)
            with patch('aks.auto_schedule._default_parallel_schedule',side_effect=AssertionError('explicit replanned')):
                self.assertEqual(_plan_source(graph(),compiler,TARGET,backend,explicit,workers=32),
                                 (explicit,None))

    def test_other_products_keep_shared_preference(self):
        compiler = offline_compiler()
        plain = graph((512,512,512))
        kernels = [graph((512,512,512),dtype) for dtype in ('f16','bf16','i8')]
        kernels += [Kernel('relu',plain.outputs[0].relu()),
                    Kernel('batched',input_tensor('a',(4,128,129)) @ input_tensor('b',(129,256)))]
        for kernel in kernels:
            base = Schedule(matrix_engine='sme',tile=(16,64,32))
            with patch.object(compiler,'inspect',return_value=SimpleNamespace(workspace_bytes=0)) as inspect:
                selected = _default_parallel_schedule(kernel,base,compiler=compiler,
                    target=TARGET,backend='llvm',workers=4)
                self.assertTrue(selected.shared_packing)
                self.assertTrue(inspect.call_args_list[0].kwargs['schedule'].shared_packing)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1','requires LX2 allocation')
class NativePrivateDefaultTests(unittest.TestCase):
    def test_default_layouts_changed_inputs_and_compiler_free_export(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler()
        rng = np.random.default_rng(927)
        for backend in ('llvm','c'):
            with NativePool(4,compiler=compiler,placement='single-numa') as pool:
                for layout in ('C','F','negative'):
                    a = rng.integers(-2,3,(257,129)).astype('f4')
                    b = np.array(rng.integers(-2,3,(129,511)),dtype='f4',order='F' if layout == 'F' else 'C')
                    if layout == 'negative':
                        a,b = a[:,::-1],b[::-1,::-1]
                    with jit(product,compiler=compiler,backend=backend,pool=pool) as function:
                        compiled = function.compile(a,b)
                        self.assertEqual(compiled.schedule.threads,4)
                        self.assertFalse(compiled.schedule.shared_packing)
                        output = guarded_empty((257,511),'f4')
                        workspace = guarded_empty((compiled.workspace_bytes,),'u1')
                        with compiled.prepare(a,b,outputs=output.array,workspace=workspace.array) as call:
                            for value in (1,2):
                                a[...] = value
                                expected = a.astype('f8') @ b.astype('f8')
                                np.testing.assert_array_equal(call(),expected)
                                output.check()
                                workspace.check()
                        directory = Path(os.environ['AKS_TEST_ARTIFACTS'])/f'private-default-{backend}-{layout}'
                        compiled.export(directory)
                        with patch.object(Compiler,'__init__',side_effect=AssertionError('compiler used on load')):
                            with load_function(directory,pool=pool) as loaded:
                                np.testing.assert_array_equal(loaded(a,b),expected)
