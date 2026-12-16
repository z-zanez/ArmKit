"""Typed private-state donation in ordinary scalar loop lowering."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel, Schedule, arange, constant_table, for_loop, gather, input_tensor, scatter
from aks import scatter_updates
from aks.control_flow import loop_region
from aks.indexed_reuse import indexed_update_values
from aks.loop_state import state_plan


def graph(dtype='f64', *, observer=False, duplicate=False, invalid=False):
    x = input_tensor('x', (32,), dtype)
    y = input_tensor('y', (32,), dtype)
    count = input_tensor('count', (), 'i32')
    def body(i, left, right):
        index = (i % 8)*4+arange(4)
        if duplicate:
            index = (i % 8)*4+arange(4)%2
        if invalid:
            index = constant_table((-1, 0, 31, 32), dtype='i32')
        first = gather(left, index)+gather(right, index)
        second = gather(left, index)-gather(right, index)
        return scatter(left, index, first), left if observer else scatter(right, index, second)
    return Kernel('scalar_updates', for_loop(count, (x, y), body))


class ScalarUpdateProofTests(unittest.TestCase):
    def test_cross_state_values_finish_before_donation(self):
        kernel = graph()
        node = kernel.outputs[0]
        region = loop_region(node)
        leaders, moving = state_plan(region, node.args[1:3])
        snapshots = indexed_update_values(region.nodes, 1)
        self.assertEqual(len(snapshots), 2)
        # The first output precedes the second update's old-left read, so it
        # cannot be donated merely because its own update is snapshotted.
        selected = scatter_updates.inplace_states(region, leaders, moving, snapshots=snapshots)
        self.assertNotIn(0, selected)
        self.assertIn(1, selected)

    def test_old_state_observer_prevents_donation(self):
        node = graph(observer=True).outputs[0]
        region = loop_region(node)
        leaders, moving = state_plan(region, node.args[1:3])
        selected = scatter_updates.inplace_states(region, leaders, moving,
            snapshots=indexed_update_values(region.nodes, 1))
        self.assertNotIn(0, selected)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativeScalarUpdateTests(unittest.TestCase):
    def test_ordered_addition_and_nonfinite_updates(self):
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'scalar-special')
        x = input_tensor('x', (32,), 'f64')
        count = input_tensor('count', (), 'i32')
        def body(i, state):
            indices = arange(4)%2
            return scatter(state, indices, gather(state, indices)*.5, reduction='add')
        kernel = Kernel('ordered_scalar_add', for_loop(count, x, body))
        for backend in ('c','llvm'):
            schedule = Schedule(matrix_engine='scalar', workspace_reuse=True, state_rotation=True)
            with patch.object(scatter_updates,'inplace_states',return_value=frozenset()):
                old = compiler.build(kernel,backend=backend,schedule=schedule)
            new = compiler.build(kernel,backend=backend,schedule=schedule)
            for head in ((1.,-1.),(np.inf,-np.inf),(np.nan,-0.)):
                values = np.arange(32,dtype='f8'); values[:2] = head
                original = values.copy()
                for steps in (0,3):
                    inputs = dict(x=values,count=np.array(steps,'i4'))
                    want, = old(**inputs)
                    got, = new(**inputs)
                    np.testing.assert_array_equal(np.isnan(got),np.isnan(want))
                    keep = ~np.isnan(want)
                    np.testing.assert_array_equal(got[keep].view('u8'),want[keep].view('u8'))
                    np.testing.assert_array_equal(values.view('u8'),original.view('u8'))

    def test_types_masks_duplicates_observers_and_zero_trips(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'scalar-updates')
        for dtype, numpy_type in (('f64','f8'), ('f32','f4'), ('i32','i4')):
            for options in ({}, {'observer':True}, {'duplicate':True}, {'invalid':True}):
                kernel = graph(dtype, **options)
                for backend in ('c','llvm'):
                    schedule = Schedule(matrix_engine='scalar', workspace_reuse=True, state_rotation=True)
                    with patch.object(scatter_updates,'inplace_states',return_value=frozenset()):
                        old = compiler.build(kernel,backend=backend,schedule=schedule)
                    new = compiler.build(kernel,backend=backend,schedule=schedule)
                    x = guarded_copy(np.arange(32,dtype=numpy_type)/4 if dtype!='i32'
                                     else np.arange(32,dtype=numpy_type))
                    y = guarded_copy(np.arange(32,dtype=numpy_type)-7)
                    out = [guarded_empty((32,),numpy_type) for _ in kernel.outputs]
                    scratch = guarded_empty(new.workspace_bytes,'u1')
                    count = np.array(0,'i4')
                    call = new.prepare(x=x.array,y=y.array,count=count,
                        outputs=tuple(v.array for v in out),workspace=scratch.array)
                    before = [v.array.copy() for v in (x,y)]
                    for steps in (0,1,3,9):
                        count[...] = steps
                        expected = old(x=x.array,y=y.array,count=count)
                        interpreted = kernel.interpret(x=x.array,y=y.array,count=count)
                        for _ in range(2):
                            call()
                            for got,want,reference in zip(out,expected,interpreted):
                                np.testing.assert_array_equal(got.array,want)
                                np.testing.assert_array_equal(got.array,reference)
                            for v,original in zip((x,y),before):
                                np.testing.assert_array_equal(v.array,original)
                            for v in (x,y,*out,scratch): v.check()


if __name__ == '__main__':
    unittest.main()
