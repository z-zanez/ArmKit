"""Bound ordering tokens preserve indexed snapshots and state ownership."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, arange, for_loop, input_tensor, scatter
from aks.assertions import after, assertion
from aks.ir import as_tensor
from aks.indexed_reuse import merged_indexed_values
from aks import scatter_updates
from test_auto_schedule import TARGET, offline_compiler


def fixture(width=17, dtype='f32', kind='ordinary'):
    x=input_tensor('x',(4*width,),dtype)
    z=input_tensor('z',(2,1),dtype)
    count=input_tensor('count',(),'i32')
    token=input_tensor('token',(),'i32')
    def body(i,state,factor,order):
        indices=arange(2*width)+(i%2)*(2*width)
        if kind=='duplicate':indices=indices%5
        elif kind=='masked':indices=indices-3
        value=state.gather(indices).reshape(2,width)
        value=value*(.25 if dtype=='f32' else 3)+factor
        flat=after(order,value).reshape(2*width)
        return scatter(after(order,state),after(order,indices),after(order,flat))
    return Kernel('ordered_indexed_snapshot',for_loop(count,x,body,captures=(z,token)))


class OrderedIndexedTests(unittest.TestCase):
    def test_bound_token_accepted_pending_assertion_rejected(self):
        x=input_tensor('x',(2,17))
        state=input_tensor('state',(68,))
        token=input_tensor('token',(),'i32')
        flag=input_tensor('flag',(),'bool')
        for order,expected in ((token,True),(as_tensor(0,'i32'),True),
                (assertion(token,flag,'before snapshot','snapshot'),False)):
            source=after(order,x+1)
            flat=source.reshape(34)
            output=scatter(after(order,state),after(order,arange(34)),after(order,flat))
            selected=merged_indexed_values(Kernel('snapshot',output).nodes,16)
            self.assertEqual(source in selected,expected)

    def test_donation_requires_consumed_old_state(self):
        compiler=offline_compiler()
        for backend in ('c','llvm'):
            selected=[]
            original=scatter_updates.donate
            def tracked(driver,node):
                result=original(driver,node)
                if result is not None:selected.append(result)
                return result
            with patch.object(scatter_updates,'donate',tracked):
                compiler._source(fixture(),backend,Schedule(matrix_engine='sve',tile=(1,16,1)),TARGET)
            self.assertTrue(selected)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker required')
class OrderedIndexedNativeTests(unittest.TestCase):
    def test_masked_duplicate_and_replayed_state_updates(self):
        import numpy as np
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'ordered-indexed-cache')
        rng=np.random.default_rng(202611022)
        for backend in ('c','llvm'):
            for dtype in ('f32','i32'):
                for kind in ('ordinary','duplicate','masked'):
                    graph=fixture(dtype=dtype,kind=kind)
                    x=guarded_copy((rng.normal(0,.1,68) if dtype=='f32' else np.arange(68)-20).astype('f4' if dtype=='f32' else 'i4'))
                    z=guarded_copy(np.array([[1],[2]],dtype='f4' if dtype=='f32' else 'i4'))
                    count=guarded_copy(np.array(0,'i4'))
                    token=guarded_copy(np.array(0,'i4'))
                    exe=compiler.build(graph,backend=backend,schedule=Schedule(matrix_engine='sve',tile=(1,16,1),workspace_reuse=True,state_rotation=True)).native(compiler)
                    out=guarded_empty((68,),x.array.dtype)
                    scratch=guarded_empty(exe.workspace_bytes,'u1')
                    bindings=dict(x=x.array[::-1],z=z.array,count=count.array,token=token.array)
                    call=exe.prepare(**bindings,outputs=(out.array,),workspace=scratch.array)
                    for n in (0,1,3,7):
                        count.array[...]=n
                        scratch.array.fill(0xa5)
                        before=x.array.copy()
                        call()
                        np.testing.assert_array_equal(out.array,graph.interpret(**bindings)[0])
                        np.testing.assert_array_equal(x.array,before)
                        for g in (x,z,count,token,out,scratch):g.check()


if __name__=='__main__':unittest.main()
