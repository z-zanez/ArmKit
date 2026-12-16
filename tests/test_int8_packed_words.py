from contextlib import contextmanager,nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import json,os,unittest
import numpy as np
from aks import Schedule,input_tensor,kernel
from aks.source_memory import buffer_input
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter,ArmLLVMEmitter
from aks.atomic_memory import _walk
from aks.runtime import Compiler
from aks.packed_reference_words import plan as word_plan
from aks.testing import guarded_copy,guarded_empty
from test_auto_schedule import TARGET
from test_narrow_reference_gather import product

@contextmanager
def previous():
    def select(driver,operand,axis):
        read=driver.packing_read
        return None if read is not None and read.dtype.value=='i8' else word_plan(driver,operand,axis)
    with patch('aks.packed_reference_words.plan',select):yield

def graph(k,transpose=False,view=False,overwrite=False,dtype='i8'):
    m,n=17,19
    a=buffer_input('a',(m+2,k+3) if view else (m,k),dtype)
    b=buffer_input('b',((n+2,k+3) if transpose else (k+2,n+3)) if view else ((n,k) if transpose else (k,n)),dtype)
    if view:a,b=a[1:-1,1:-2],b[1:-1,1:-2]
    return kernel(product).trace(a,b,buffer_input('out',(m,n),'i32' if dtype=='i8' else 'f32'),
        input_tensor('count',(),'i32'),input_tensor('offset',(),'i32'),transpose=transpose,overwrite=overwrite)

class SourceTests(unittest.TestCase):
    def test_word_contracts_and_selection(self):
        from llvmlite import binding
        from aks.reference_memory import validate_instruction,validate_program
        from test_int8_packed_words_runtime import word_program
        for count in (4,2147483647):
            self.assertTrue(validate_program(word_program(1,count)))
        for count in (0,1,2,3,2147483648):
            with self.assertRaises(ValueError):validate_program(word_program(1,count))
        p=word_program(1,4);ins=next(i for i in _walk(p.body) if i.attrs.get('packed_word'))
        for attrs in (dict(ins.attrs,packed_word=1),dict(ins.attrs,packed_pair=True),
                      dict(ins.attrs,storage='f16'),dict(ins.attrs,storage='u8'),
                      dict(ins.attrs,contiguous=True)):
            with self.assertRaises((ValueError,TypeError)):validate_instruction(replace(ins,attrs=attrs))
        for k in (17,64,65,66,67):
            for transposed in (False,True):
                for view in (False,True):
                    g=graph(k,transposed,view)
                    s=Schedule(matrix_engine='sme',tile=(16,32,32),workspace_reuse=True)
                    with previous():old=lower_sme(g,s,TARGET)
                    new=lower_sme(g,s,TARGET)
                    self.assertTrue(any(i.attrs.get('packed_word') for i in _walk(new.body)))
                    self.assertEqual(old.workspace_bytes,new.workspace_bytes)
                    self.assertNotEqual(ArmCEmitter().emit(old),ArmCEmitter().emit(new))
                    binding.parse_assembly(ArmLLVMEmitter().emit(new)).verify()
        print('INT8_WORD_SOURCE_PASS',flush=True)

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class MatrixTests(unittest.TestCase):
    def test_integer_results_masks_views_and_overwrites(self):
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'cache')
        rng=np.random.default_rng(26111101)
        for backend in ('c','llvm'):
            for k in (64,65,66,67):
                for transposed in (False,True):
                    view=k%2==1;overwrite=k%2==0
                    g=graph(k,transposed,view,overwrite)
                    values={}
                    for n in g.inputs:
                        name=n.attr('name')
                        if name in ('a','b'):
                            values[name]=guarded_copy(rng.integers(-128,128,n.shape,dtype='i1'))
                    values['out']=guarded_empty((17,19),'i4')
                    args={key:value.array for key,value in values.items()}
                    initial=args['a'].copy()
                    with previous():old=compiler.build(g,backend=backend,schedule=Schedule(matrix_engine='sme',tile=(16,32,32),workspace_reuse=True))
                    new=compiler.build(g,backend=backend,schedule=Schedule(matrix_engine='sme',tile=(16,32,32),workspace_reuse=True))
                    work=[guarded_empty(e.workspace_bytes,'u1') for e in (old,new)]
                    for count,offset in ((0,0),(1,-1),(1,0),(3,2),(1,17)):
                        results=[]
                        for exe,w in zip((old,new),work):
                            args['a'][:]=initial;args['out'].fill(17)
                            exe(**args,count=np.array(count,'i4'),offset=np.array(offset,'i4'),workspace=w.array)
                            results.append((args['out'].copy(),args['a'].copy()))
                            for guard in (*values.values(),*work):guard.check()
                        for x,y in zip(results[0],results[1]):np.testing.assert_array_equal(x,y)
                        if count==1 and offset==0:
                            a=initial[1:-1,1:-2] if view else initial
                            b=args['b'][1:-1,1:-2] if view else args['b']
                            expected=a.astype('i8')@(b.astype('i8').T if transposed else b.astype('i8'))
                            np.testing.assert_array_equal(results[1][0],expected)
        print('INT8_WORD_MATRIX_PASS',flush=True)
