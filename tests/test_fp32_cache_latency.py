import os
import json
import subprocess
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import ExecutionResources, Kernel, input_tensor, jit, Target
from aks.cache_locality import fp32_grid
from aks.bound_matrix_layout import gather_operand
from aks.compiler_pipeline import plan_source
from aks.runtime import Compiler, Executable
from aks.plan_choice import ChoiceExecutable
from aks.choice_artifact import ChoiceArtifact
from aks.function_bundle import FunctionBundle
from aks.types import TensorType, DType
from test_auto_schedule import TARGET, offline_compiler


def matmul(a, b):
    return a @ b


def transposed_matmul(a, b):
    return a.T @ b


class CacheGridTests(unittest.TestCase):
    def test_gather_follows_tile_reuse(self):
        for lanes in (4,8,16):
            for tail in (1,2,3):
                self.assertTrue(gather_operand((lanes+tail,4*lanes,2*lanes),lanes))
                for shape in ((lanes+tail,3*lanes,2*lanes),(lanes+tail,5*lanes,2*lanes),
                              (2*lanes+tail,4*lanes,2*lanes),(lanes+tail,4*lanes,8*lanes)):
                    self.assertFalse(gather_operand(shape,lanes))

    def test_cache_capacity_and_masked_work(self):
        for lanes in (4, 8, 16):
            tile = (2*lanes, 2*lanes, 32)
            for m in (4*lanes, 35*lanes, 36*lanes, 83*lanes):
                for n in (2*lanes, 47*lanes, 80*lanes):
                    for k in (64, 705, 1701, 4096):
                        for cache in (None, 0, 192*1024, 768*1024, 2*1024*1024):
                            result = fp32_grid(tile, (m,n,k), lanes, cache)
                            if result != tile:
                                self.assertGreater(4*k*n, cache)
                                self.assertLessEqual(4*k*(result[0]+(result[1]+1)//2)+4*result[0]*result[1], cache)
                                work = lambda t: ((m+t[0]-1)//t[0])*((n+t[1]-1)//t[1])*t[0]*t[1]
                                self.assertLessEqual(work(result), work(tile))

    def test_streamed_rhs_does_not_require_the_full_panel_resident(self):
        tile = (32, 32, 32)
        budget = 768 * 1024
        edge = (budget - 4 * 64 * 16) // (4 * (64 + 8))
        for k, expected in ((edge, (64, 16)), (edge + 1, (32, 32))):
            self.assertEqual(fp32_grid(tile, (3072, 3008, k), 16, budget)[:2], expected)

    def test_normal_offline_planning_and_explicit_schedule(self):
        compiler = offline_compiler()
        for size, expected in ((192, (32,32)), (704, (64,16)), (1216,(64,16)), (4032,(64,16))):
            a = input_tensor('a', (size,size))
            b = input_tensor('b', (size,size))
            kernel = Kernel('gemm', a@b)
            with patch('aks.cache_locality.private_l2_bytes', side_effect=AssertionError('offline host query')):
                selected, _ = plan_source(kernel, compiler, TARGET, 'llvm', None,
                    resources=ExecutionResources(TARGET,1,768*1024))
                self.assertEqual(selected.tile[:2], expected)
                self.assertEqual(bool(selected._fp32_panel_depth), size == 4032)
                explicit, _ = plan_source(kernel, compiler, TARGET, 'llvm', selected,
                    resources=ExecutionResources(TARGET,1,192*1024))
                self.assertEqual(explicit, selected)
        kernel=Kernel('parallel',input_tensor('a',(704,704))@input_tensor('b',(704,704)))
        selected,_=plan_source(kernel,compiler,TARGET,'llvm',None,workers=4,
            resources=ExecutionResources(TARGET,4,768*1024))
        self.assertEqual(selected.tile[:2],(32,32))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution')
class NativeMatrixTests(unittest.TestCase):
    def test_missing_fa64_retains_packing(self):
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])
        compiler=Compiler(cache_dir=root/'features')
        target=Target.host()
        for backend in ('c','llvm'):
            for enabled in (True,False):
                selected=target if enabled else replace(target,features=tuple(f for f in target.features if f!='sme-fa64'))
                a=np.ones((18,32),dtype='f4');b=np.ones((32,64),dtype='f4')
                with jit(matmul,compiler=compiler,target=selected,backend=backend) as fn:
                    executable=fn.compile(a,b)
                    features=executable.executable.branches[0].metadata['metadata']['target']['features']
                    self.assertEqual('sme-fa64' in features,enabled and 'sme-fa64' in target.features)
                    np.testing.assert_array_equal(executable(a,b),32.)
            a=np.ones((32,18),dtype='f4');b=np.ones((32,64),dtype='f4')
            with jit(transposed_matmul,compiler=compiler,target=target,backend=backend) as fn:
                executable=fn.compile(a,b)
                features=executable.executable.branches[0].metadata['metadata']['target']['features']
                self.assertNotIn('sme-fa64',features)
                np.testing.assert_array_equal(executable(a,b),32.)

    def test_cpp_bound_layout(self):
        from aks.cpp import compile_native
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])
        compiler=Compiler(cache_dir=root/'cpp-cache')
        target=Target.host()
        for backend,n in ((b,n) for b in ('c','llvm') for n in (32,64)):
            name=f'{backend}-{n}'
            spec=root/f'{name}-cpp.json'
            spec.write_text(json.dumps(dict(arguments=dict(a=dict(shape=[19,32],dtype='f32'),
                b=dict(shape=[32,n],dtype='f32')),backend=backend,target=target.to_dict())))
            with patch.object(Executable,'__init__',side_effect=AssertionError('C++ build loaded Python artifact')):
                destination=compile_native(Path(__file__),'matmul',spec,root/f'{name}-cpp',compiler=compiler)
            self.assertEqual(json.loads((destination/'interface.json').read_text())['kind'],'choice')
            binary=root/f'{name}-consumer'
            result=subprocess.run([compiler.identity['compiler'],*compiler.toolchain.flags,
                '-std=c++17','-O2','-Wall','-Wextra','-Werror','-I'+str(destination/'include'),
                str(Path(__file__).with_name('cpp_fp32_bound.cpp')),'-lstdc++','-ldl','-o',str(binary)],
                capture_output=True,text=True,timeout=120)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            result=subprocess.run([str(binary),str(destination),'19',str(n),'32'],capture_output=True,text=True,timeout=120,
                env=dict(os.environ,PATH='/no-python-or-compiler',PYTHONPATH='',PYTHONHOME=''))
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertIn('CPP_FP32_BOUND_PASS',result.stdout)

    def test_bound_layout_roundtrip_and_rebinding(self):
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])
        compiler = Compiler(cache_dir=root/'cache')
        target = Target.host()
        rng = np.random.default_rng(731)
        for backend in ('c','llvm'):
            for m,n,k in ((17,16,16),(19,32,32),(35,32,32),(19,48,32),(18,64,32),(33,17,35),(20,64,63)):
                with jit(matmul,compiler=compiler,target=target,backend=backend) as fn:
                    a=rng.uniform(-1,1,(m,k)).astype('f4'); b=rng.uniform(-1,1,(k,n)).astype('f4')
                    compiled=fn.compile(a,b)
                    self.assertIs(type(compiled.executable),ChoiceExecutable)
                    spec=(TensorType(a.shape,DType('f32')),TensorType(b.shape,DType('f32')))
                    with patch.object(Executable,'__init__',side_effect=AssertionError('unloaded artifact')):
                        artifact=fn.compile_artifact(*spec)
                        self.assertIs(type(artifact.executable),ChoiceArtifact)
                        path=artifact.export(root/f'{backend}-{m}-{n}-{k}')
                    with FunctionBundle(path).load() as loaded:
                        for aa,bb in ((a,b),(a[::-1],b),(a[:,::-1],b[::-1]),
                                      (a.T.copy().T,b.T.copy().T)):
                            reference=compiled.executable.branches[-1](**dict(zip(compiled.input_names,(aa,bb))))[0]
                            for executable in (compiled,loaded):
                                backing=np.full(m*n+32,12345,dtype='f4')
                                work=np.full(compiled.workspace_bytes+128,165,dtype='u1')
                                with executable.prepare(aa,bb,outputs=backing[16:-16].reshape(m,n),workspace=work[64:-64]) as call:
                                    for _ in range(2):
                                        call()
                                        np.testing.assert_array_equal(backing[16:-16].view('u4'),reference.ravel().view('u4'))
                                for guard in (backing[:16],backing[-16:]):np.testing.assert_array_equal(guard,12345)
                                for guard in (work[:64],work[-64:]):np.testing.assert_array_equal(guard,165)
                    print('BOUND_LAYOUT_PASS',backend,m,n,k,flush=True)

    def test_cache_grid_random_and_views(self):
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])
        compiler = Compiler(cache_dir=root/'grid-cache')
        target = Target.host()
        rng=np.random.default_rng(734)
        for backend in ('c','llvm'):
            for m,n,k in ((704,704,704),(448,448,448),(320,720,289),(641,639,641),(639,641,641)):
                a=rng.uniform(-.5,.5,(m,k)).astype('f4'); b=rng.uniform(-.5,.5,(k,n)).astype('f4')
                with jit(matmul,compiler=compiler,backend=backend,
                         resources=ExecutionResources(target,1,768*1024)) as fn:
                    for aa,bb in ((a,b),(a[:,::-1],b[::-1]),(a.T.copy().T,b.T.copy().T)):
                        result=fn(aa,bb)
                        expected=aa.astype('f8')@bb.astype('f8')
                        np.testing.assert_allclose(result,expected,rtol=1e-3,atol=5e-5)
                    print('CACHE_GRID_PASS',backend,m,n,k,flush=True)


if __name__=='__main__':unittest.main(verbosity=2)
