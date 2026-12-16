"""Related select branches preserve mask, coordinate and observation semantics."""
import ctypes as C
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel, Schedule, Target, TensorType, OperatorBundle, input_tensor, select, jit
from aks.runtime import Compiler
from aks.select_group import plans
from aks.transforms import common_subexpressions


def paired(x, mask):
    power = (x.abs() + .125) ** 1.25
    condition = mask > 0
    return select(condition, power+1, x), select(condition, power*2, x+1)


class GroupPlanTests(unittest.TestCase):
    def test_shared_costly_branch_and_external_observer(self):
        x, mask = (input_tensor(name, (37,)) for name in ('x', 'mask'))
        graph = common_subexpressions(Kernel('paired', paired(x, mask)))
        table = plans(graph)
        self.assertEqual(len(table), 2)
        self.assertTrue(any(n.op == 'pow' for choice in table.values() for p in choice.values() for n in p[2]))
        power = x ** 1.25
        graph = Kernel('observed', (select(mask>0, power+1, x), select(mask>0, power*2, x+1), power))
        table = plans(common_subexpressions(graph))
        self.assertFalse(any(n.op == 'pow' for choice in table.values() for p in choice.values() for n in p[2]))

    def test_effects_and_reductions_are_excluded(self):
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        x, mask = (input_tensor(name, (37,)) for name in ('x', 'mask'))
        token = assertion(as_tensor(0, 'i32'), as_tensor(True, 'bool'), 'select', 'guard')
        for value in (after(token, x ** 1.25), (x.sum() ** 1.25).broadcast_to((37,)), x*x):
            graph = Kernel('excluded', (select(mask>0, value+1, x), select(mask>0, value*2, x+1)))
            self.assertEqual(plans(common_subexpressions(graph)), {})


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativeGroupTests(unittest.TestCase):
    def setUp(self):
        self.compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'select-group')

    def compare(self, graph, data, backend, *, strided=False):
        schedule = Schedule(**self.compiler.plan(graph, backend=backend)['schedule'])
        self.assertEqual(schedule.matrix_engine, 'sve')
        if strided:
            schedule = replace(schedule, output_layout='strided')
        candidate = self.compiler.build(graph, backend=backend, schedule=schedule)
        with patch('aks.select_group.lower', return_value=None):
            previous = self.compiler.build(graph, backend=backend, schedule=schedule)
        for pattern in ('none', 'all', 'mixed'):
            data['mask'].fill(pattern != 'none')
            if pattern == 'mixed':
                data['mask'].flat[::2] = 0
            expected = previous(**data)
            guards = [np.full((*o.shape[:-1], o.shape[-1]*2+3), -98765., dtype='f4') for o in graph.outputs]
            outputs = tuple(g[..., 1:-2:2][..., ::-1] for g in guards) if strided else None
            call = candidate.prepare(**data, outputs=outputs)
            for _ in range(2):
                for got, want in zip(call(), expected):
                    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
                    finite = ~np.isnan(want)
                    np.testing.assert_array_equal(got[finite].view('u4'), want[finite].view('u4'))
            if strided:
                for g in guards:
                    np.testing.assert_array_equal(g[..., ::2], np.float32(-98765.))
                    np.testing.assert_array_equal(g[..., -2:], np.float32(-98765.))

    def test_masks_interleaving_observers_and_coordinates(self):
        for shape in ((1,), (37,), (3, 19)):
            x, mask = (input_tensor(name, shape) for name in ('x', 'mask'))
            a,b = paired(x,mask)
            q = (x.abs()+.25) ** 1.75
            other = x > .5
            u,v = select(other, q+a, b), select(other, q*b, a)
            graphs = (Kernel('paired', (a,b)), Kernel('interleaved', (u,v,a+b,q)))
            values = np.resize(np.array([0,-0.,-2,.1,2,87,1e-38,np.inf,-np.inf,np.nan], 'f4'), shape)
            for graph in graphs:
                for backend in ('c','llvm'):
                    self.compare(graph, dict(x=values[..., ::-1],mask=np.zeros(shape,'f4')), backend,
                                 strided=len(shape)==2)

    def test_prefix_and_export(self):
        size = 37
        for backend in ('c', 'llvm'):
            with jit(paired, compiler=self.compiler, target=Target.host(), backend=backend) as fn:
                compiled = fn.compile_artifact(TensorType((size,),'f32'),TensorType((size,),'f32'))
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / 'bundle'
                    compiled.executable.export(path)
                    with patch('subprocess.run',side_effect=AssertionError('load recompiled')):
                        exe = OperatorBundle(path).load()
                    values = np.linspace(-1,2,size,dtype='f4')[::-1]
                    masks = np.arange(size,dtype='f4') % 2
                    data = {n.attr('name'):a for n,a in zip(exe.kernel.inputs,(values,masks))}
                    want = exe(**data)
                    storage = [np.full(size+4,-12345.,dtype='f4') for _ in want]
                    call = exe.prepare(**data,outputs=tuple(s[2:-2] for s in storage))
                    prefix = C.CDLL(str(exe.library)).aks_kernel_prefix
                    pointer = C.POINTER(C.c_void_p)
                    prefix.argtypes = [pointer,pointer,C.POINTER(C.c_int64),C.c_void_p,C.c_int64]
                    prefix.restype = C.c_int
                    for count in (0,1,7,16,17,36,37):
                        for s in storage: s.fill(-12345.)
                        self.assertEqual(prefix(call._inputs,call._outputs,call._strides,call._workspace_pointer,count),0)
                        for s,expected in zip(storage,want):
                            np.testing.assert_array_equal(s[2:2+count].view('u4'),expected[:count].view('u4'))
                            np.testing.assert_array_equal(s[:2],np.float32(-12345.))
                            np.testing.assert_array_equal(s[2+count:],np.float32(-12345.))


if __name__ == '__main__':
    unittest.main()
