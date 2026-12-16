import os
import unittest

import numpy as np
from aks import bfloat16_dtype, input_tensor, jit, kernel
from examples.source_expert_dispatch import dispatch, grouped


@kernel
def tensor_count(values):
    return values[0] * len(values)


class SourceCollectionLengthTests(unittest.TestCase):
    def test_length_is_static_for_tuple_and_list(self):
        a = input_tensor('a', (3,), 'f32')
        data = np.arange(3, dtype='f4')
        for collection in ((a, a), [a, a, a]):
            g = tensor_count.trace(collection)
            np.testing.assert_array_equal(g.interpret(a=data)[0], data * len(collection))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1', 'scheduled Arm execution required')
class NativeExpertDispatchTests(unittest.TestCase):
    def test_reroute_and_expert_products(self):
        tokens = np.arange(5*17, dtype='f4').reshape(5,17).astype(bfloat16_dtype())
        ids = np.array([[0,1],[0,2],[2,3],[0,1],[3,2]], dtype='i4')
        replacement = np.array([[1,1],[0,1],[1,0],[0,1],[1,0]], dtype='i4')
        rng = np.random.default_rng(32)
        weights = tuple(rng.normal(0,.1,(17,9)).astype(bfloat16_dtype()) for _ in range(4))
        for backend in ('c','llvm'):
            with jit(dispatch.definition, backend=backend) as route, jit(grouped.definition,backend=backend) as gemm:
                current=ids.copy()
                with route.prepare(tokens,current,len(weights)) as prepared:
                    for distribution in (ids,replacement):
                        current[:]=distribution
                        packed, order, ends=prepared()
                        slots=np.argsort(current.ravel(),kind='stable').astype('i4')
                        np.testing.assert_array_equal(order,slots)
                        np.testing.assert_array_equal(ends,np.bincount(current.ravel(),minlength=4).cumsum())
                        np.testing.assert_array_equal(packed,tokens[slots//2])
                        parts=tuple(np.split(packed,ends[:-1]))
                        outputs=gemm(parts,weights)
                        self.assertEqual(len(outputs),len(weights))
                        for out, x, w in zip(outputs,parts,weights):
                            np.testing.assert_allclose(out,x.astype('f8')@w.astype('f8'),rtol=3e-4,atol=3e-5)
