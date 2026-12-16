import os
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel,input_tensor,Schedule,Target
from aks.runtime import Compiler

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','allocated Arm worker')
class InplaceNativeTests(unittest.TestCase):
    def test_views_and_multiple_outputs(self):
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'alias-cache')
        for shape in ((8,), (3,29)):
            x=input_tensor('x',shape)
            split=shape[-1]//2
            k=Kernel('split_outputs',(x[...,:split]+1,x[...,split:]*2))
            for backend in ('c','llvm'):
                chosen=compiler.plan(k,backend=backend,target=Target.host())
                schedule=Schedule(**{**chosen['schedule'],'output_layout':'strided'})
                exe=compiler.build(k,backend=backend,schedule=schedule,target=Target.host())
                for reverse in (False,True):
                    base=np.arange(np.prod(shape),dtype='f4').reshape(shape)
                    raw=base[...,::-1] if reverse else base
                    expected=k.interpret(x=raw.copy())
                    call=exe.prepare(x=raw,outputs=(raw[...,:split],raw[...,split:]))
                    call()
                    for result,want in zip((raw[...,:split],raw[...,split:]),expected):
                        np.testing.assert_array_equal(result,want)

    def test_cross_output_old_value_rejected(self):
        x=input_tensor('x',(16,))
        k=Kernel('dependent',(x[:8]+1,x[:8]+2))
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'alias-cache')
        for backend in ('c','llvm'):
            exe=compiler.build(k,backend=backend)
            raw=np.arange(16,dtype='f4')
            with self.assertRaisesRegex(ValueError,'dependency proof'):
                exe.prepare(x=raw,outputs=(raw[:8],raw[8:]))

if __name__=='__main__':unittest.main()
