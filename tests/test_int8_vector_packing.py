from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from aks import Schedule
from aks.int8_pack_regions import select_schedule
from test_packed_traversal import make_kernel, schedule_for, target


class Int8VectorPolicyTests(unittest.TestCase):
    def test_larger_macros_do_not_change_long_reduction_ownership(self):
        from aks.cache_gemm import candidate_schedule
        from test_cache_gemm_policy import base, graph
        native=replace(target(),sve_bits=512)
        selected=candidate_schedule(graph(2048,2048,8192,dtype='i8'),
            replace(base('i8'),task_shape=(256,512)),native,768<<10)
        self.assertEqual(selected.cache_block[:2],(128,128))
        self.assertEqual(selected.task_policy,'dynamic')

    def test_cache_budget_and_serialized_choice(self):
        schedule = schedule_for('i8')
        for k,cache,expected in ((2048,768<<10,False),(4096,768<<10,True),
                                 (2048,384<<10,True),(4096,None,False)):
            with patch('aks.cache_locality.private_l2_bytes',return_value=cache):
                selected=select_schedule(make_kernel(128,256,k,'i8'),schedule,replace(target(),sve_bits=512))
            self.assertEqual(selected._int8_vector_pack,expected)
            self.assertEqual(Schedule(**json.loads(json.dumps(selected.to_dict()))),selected)
        self.assertNotIn('_int8_vector_pack',schedule.to_dict())

    def test_other_precisions_and_scaled_products_are_unchanged(self):
        for kind in ('f16','bf16','f32'):
            schedule=schedule_for(kind)
            with patch('aks.cache_locality.private_l2_bytes',return_value=768<<10):
                selected=select_schedule(make_kernel(128,256,4096,kind),schedule,replace(target(),sve_bits=512))
            self.assertFalse(selected._int8_vector_pack)
        with patch('aks.cache_locality.private_l2_bytes',return_value=768<<10):
            selected=select_schedule(make_kernel(128,256,4096,'i8',grouped=True),
                                     schedule_for('i8'),replace(target(),sve_bits=512))
        self.assertFalse(selected._int8_vector_pack)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','scheduled SME execution required')
class Int8VectorNativeTests(unittest.TestCase):
    def test_packing_bytes_layouts_and_replay(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        rng=np.random.default_rng(15115)
        with tempfile.TemporaryDirectory() as temporary:
            compiler=Compiler(cache_dir=Path(temporary)/'cache')
            for backend in ('c','llvm'):
                for shape in ((64,96,128),(65,129,131),(17,65,3)):
                    m,n,k=shape
                    graph=make_kernel(m,n,k,'i8')
                    for options in ({},{'packed_layout':'tile-interleaved'},
                                    {'packed_layout':'tile-interleaved','cache_block':(32,64,64)}):
                        schedule=replace(schedule_for('i8'),_int8_pack_regions=True,**options)
                        old=compiler.build(graph,backend=backend,schedule=schedule)
                        new=compiler.build(graph,backend=backend,schedule=replace(schedule,_int8_vector_pack=True))
                        self.assertEqual(old.workspace_bytes,new.workspace_bytes)
                        a=rng.integers(-128,128,(m,k),dtype='i1')
                        b=rng.integers(-128,128,(k,n),dtype='i1')
                        # Odd leading strides exercise unaligned full-word loads.
                        pa=np.zeros((m,k+1),dtype='i1');pa[:,:k]=a
                        pb=np.zeros((k,n+1),dtype='i1');pb[:,:n]=b
                        views=((a,b),(a.T.copy().T,b.T.copy().T),
                               (a[::-1],b[::-1]),(pa[:,:k],pb[:,:n]))
                        for left,right in views:
                            reference=left.astype('i4')@right.astype('i4')
                            packed=[]
                            for exe in (old,new):
                                out=guarded_empty((m,n),'i4')
                                work=guarded_empty((exe.workspace_bytes,),'u1');work.array.fill(165)
                                exe(a=left,b=right,outputs=(out.array,),workspace=work.array)
                                np.testing.assert_array_equal(out.array,reference)
                                out.check();work.check();packed.append(work.array.copy())
                            np.testing.assert_array_equal(*packed)

if __name__=='__main__':unittest.main()
