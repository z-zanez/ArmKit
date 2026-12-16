"""Write independent GEMM column tasks directly into a caller output view."""
import argparse
import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.pool import NativePool
from aks.runtime import Compiler


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=('llvm','c'),default='llvm')
    args=parser.parse_args()
    compiler,target=Compiler(),Target.host()
    a,b=input_tensor('a',(6,128)),input_tensor('b',(128,513))
    rng=np.random.default_rng(17)
    inputs=dict(a=rng.normal(size=a.shape).astype('f4'),b=rng.normal(size=b.shape).astype('f4'))
    storage=np.zeros((6,1026),'f4')
    output=storage[:,::2]
    with NativePool(2,compiler=compiler) as pool:
        exe=compiler.build(Kernel('column_product',a@b),backend=args.backend,pool=pool,
            schedule=Schedule(threads=2,task_axis=1,task_rows=128,output_layout='strided',
                matrix_engine='sme',tile=(target.sme_bits//32,target.sme_bits//16,32)))
        prepared=exe.prepare_launch(**inputs,outputs=(output,))
        prepared()
        np.testing.assert_allclose(output,inputs['a']@inputs['b'],rtol=1e-4,atol=1e-4)
        np.testing.assert_array_equal(storage[:,1::2],0)
        print('COLUMN_PARTITION_PASS',args.backend,len(exe.plan.tasks),'direct output tasks')


if __name__ == '__main__': main()
