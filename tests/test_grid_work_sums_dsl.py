"""Coordinate-dependent ordinary DSL programs exercise complete-grid sums."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Buffer,constant_table,load_block,store_block,program_id


def prefix_projection(a:Buffer,b:Buffer,out:Buffer):
    q,h=program_id(0),program_id(1)
    rows,width,columns=a.shape[2],a.shape[3],b.shape[3]
    state=constant_table((0.0,)).broadcast_to((rows,columns))
    for block in range(q+1):
        x=load_block(a,(h,block,0,0),(1,1,rows,width)).reshape(rows,width)
        w=load_block(b,(h,block,0,0),(1,1,width,columns)).reshape(width,columns)
        state=state+x@w
    store_block(out,(h,q,0,0),state.reshape(1,1,rows,columns))


class PrefixWorkTests(unittest.TestCase):
    def test_regular_dsl_sums_coordinate_dependent_products(self):
        from aks import ExecutionResources,TensorType,jit
        from aks.logical_tile_plans import inspect_candidates
        from test_auto_schedule import TARGET,offline_compiler
        compiler=offline_compiler()
        for count in (7,17):
            args=(TensorType((2,count,5,31)),TensorType((2,count,31,9)),TensorType((2,count,5,9)))
            with jit(prefix_projection,compiler=compiler,resources=ExecutionResources(TARGET,4,128<<10)) as fn:
                current=inspect_candidates(fn[(count,2)],args,{})['candidates'][0]['plan']
                with patch('aks.work_grid.sum_coordinate_work',return_value=None):
                    preceding=inspect_candidates(fn[(count,2)],args,{})['candidates'][0]['plan']
            a=preceding['lowered_work']['operations']['arm_mopa']
            b=current['lowered_work']['operations']['arm_mopa']
            self.assertEqual(b['lower'],b['upper'])
            self.assertLess(b['upper'],a['upper'])
            self.assertEqual(2*count*b['upper'],a['upper']*(count+1))
            self.assertEqual(current['numerical_source_hashes'],preceding['numerical_source_hashes'])
            print('PREFIX_WORK',count,a,b,flush=True)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm execution required')
class NativePrefixWorkTests(unittest.TestCase):
    def test_normal_entry_replay_and_export(self):
        from aks import CpuTopology,FunctionBundle,jit
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'coordinate-prefix'
        compiler=Compiler(cache_dir=root/'cache')
        cpus=CpuTopology.host().select(4,policy='single-numa')
        rng=np.random.default_rng(20261105);h,p,m,k,n=2,7,5,31,9
        a=guarded_copy(rng.normal(0,.125,(h,p,m,k)).astype('f4'))
        b=guarded_copy(rng.normal(0,.125,(h,p,k,n)).astype('f4'))
        out=guarded_empty((h,p,m,n),'f4')
        with NativePool(4,cpus=cpus,compiler=compiler) as pool:
            for backend in ('c','llvm'):
                with jit(prefix_projection,compiler=compiler,pool=pool,backend=backend) as fn:
                    compiled=fn[(p,h)].compile(a.array,b.array,out.array)
                    for _ in range(2):
                        out.array.fill(np.nan);compiled(a.array,b.array,out.array)
                        expected=np.cumsum(a.array.astype('f8')@b.array.astype('f8'),axis=1)
                        np.testing.assert_allclose(out.array,expected,rtol=3e-5,atol=2e-6)
                        for guard in (a,b,out):guard.check()
                        a.array[:]*=-.5
                    path=compiled.export(root/backend)
                    with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('recompile')):
                        with FunctionBundle(path).load(pool=pool) as saved:
                            out.array.fill(np.nan);saved(a.array,b.array,out.array)
                            expected=np.cumsum(a.array.astype('f8')@b.array.astype('f8'),axis=1)
                            np.testing.assert_allclose(out.array,expected,rtol=3e-5,atol=2e-6)
                    for guard in (a,b,out):guard.check()
                    print('PREFIX_NATIVE_PASS',backend,flush=True)

if __name__=='__main__':unittest.main()
