"""CSR feature aggregation with fused bias/ReLU and reusable prepared inputs."""
import argparse
import numpy as np
from aks import jit, sparse


def projection(values,columns,offsets,features,bias):
    return (sparse.csr_spmm(values,columns,offsets,features)+bias).relu()


def exercise(function):
    values = np.array([2,-1,3,1,-2],'f4')
    columns = np.array([3,1,1,0,2],'i4')
    offsets = np.array([0,0,3,4,5],'i4')
    features = np.arange(20,dtype='f4').reshape(4,5)[:,::-1]
    bias = np.array([-2,-1,0,1,2],'f4')
    with function.prepare(values,columns,offsets,features,bias) as call:
        for _ in range(2):
            wanted = np.zeros((4,5),'f4')
            for row in range(4):
                for position in range(offsets[row],offsets[row+1]):
                    wanted[row] += values[position]*features[columns[position]]
            np.testing.assert_array_equal(call(),np.maximum(wanted+bias,0))
            values += 1
            columns[0] = 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=('c','llvm'),default='llvm')
    args = parser.parse_args()
    with jit(projection,backend=args.backend) as function:
        exercise(function)
    print('SOURCE_SPARSE_PROJECTION_PASS',args.backend,flush=True)


if __name__ == '__main__': main()
