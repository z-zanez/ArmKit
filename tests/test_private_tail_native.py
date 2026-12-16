import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Buffer,load_block,store_block,arange,gather,scatter,jit,FunctionBundle,bfloat16_dtype
from aks.runtime import Compiler,file_hash
from aks.private_contiguous import origin as selected_origin
from aks.testing import guarded_copy,guarded_empty

def update(x:Buffer,out:Buffer,offset,count):
    state=load_block(x,(0,),x.shape)
    for i in range(count):
        lanes=arange(16)
        indices=lanes+offset
        values=gather(state,indices,mask=(lanes%5).ne(1),other=0)+1
        state=scatter(state,indices,values,mask=(lanes%7).ne(2))
    store_block(out,(0,),state)

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled native checks required')
class PrivateTailNativeTests(unittest.TestCase):
    def test_normal_entry_and_compiler_free_export(self):
        root=Path(os.environ['AKS_TEST_ARTIFACTS']);compiler=Compiler(cache_dir=root/'source-cache')
        for backend in ('c','llvm'):
            for dtype in ('f4','i4','f2',bfloat16_dtype()):
                x=guarded_copy(np.arange(7).astype(dtype));out=guarded_empty((7,),dtype)
                offset=np.array(11,'i4');count=np.array(3,'i4')
                with patch('aks.private_contiguous.origin',lambda *args,**kwargs:selected_origin(*args,masked_tail=False)):
                    with jit(update,compiler=compiler,backend=backend) as prior:
                        old=prior.compile(x.array,out.array,offset,count)
                        before=old.export(root/f'before-{backend}-{np.dtype(dtype).name}')
                with jit(update,compiler=compiler,backend=backend) as fn:
                    exe=fn.compile(x.array,out.array,offset,count)
                    for begin,trips in ((-3,3),(0,0),(3,3),(6,1),(7,3),(2147483640,2)):
                        offset[...]=begin;count[...]=trips
                        expected=x.array.copy()
                        for _ in range(max(0,trips)):
                            values=[]
                            for lane in range(16):
                                idx=np.int32((begin+lane+2**31)%2**32-2**31).item()
                                value=float(expected[idx]) if 0<=idx<7 and lane%5!=1 else 0.
                                values.append(value+1)
                            for lane,value in enumerate(values):
                                idx=np.int32((begin+lane+2**31)%2**32-2**31).item()
                                if 0<=idx<7 and lane%7!=2:expected[idx]=value
                        exe(x.array,out.array,offset,count)
                        np.testing.assert_array_equal(out.array.astype('f8'),expected.astype('f8'))
                        x.check();out.check()
                    path=exe.export(root/f'export-{backend}-{np.dtype(dtype).name}')
                    old_hashes=sorted(file_hash(p) for p in Path(before).rglob('*.so'))
                    new_hashes=sorted(file_hash(p) for p in Path(path).rglob('*.so'))
                    self.assertTrue(old_hashes and new_hashes)
                    self.assertNotEqual(old_hashes,new_hashes)
                    x.array[:]=x.array*2;offset[...]=3;count[...]=2
                    exe(x.array,out.array,offset,count);expected=out.array.view('u1').copy()
                    with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('replay compiled')):
                        with FunctionBundle(path).load() as replay:replay(x.array,out.array,offset,count)
                    np.testing.assert_array_equal(out.array.view('u1'),expected)
                    x.check();out.check()
