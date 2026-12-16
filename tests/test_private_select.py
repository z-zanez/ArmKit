"""Address selection retains private snapshot values, effects and vector tails."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, arange, for_loop, input_tensor, select
from aks import private_select


def graph(dtype='f32', groups=3, rows=5, columns=17, *, changing=True):
    x = input_tensor('x', (groups, rows, columns), dtype)
    offset = input_tensor('offset', (), 'i32')
    count = input_tensor('count', (), 'i32')
    def body(i, state, start):
        coordinate = arange(groups).reshape(groups, 1, 1)
        choice = (coordinate+start+i) % groups
        result = state[0].reshape(1, rows, columns).broadcast_to(state.shape)
        for index in range(1, groups):
            result = select(choice.eq(index), state[index].reshape(1, rows, columns), result)
        if changing:
            result = result+state if dtype == 'i32' else (result.cast('f32')*.25+state.cast('f32')*.5).cast(dtype)
        return result
    return Kernel('private_slice_selection', for_loop(count, x, body, captures=(offset,)))


class PrivateSelectionTests(unittest.TestCase):
    def test_rejects_public_reads_and_varying_condition(self):
        from types import SimpleNamespace
        d = SimpleNamespace(materialized={}, region_values={}, filling_materialized=set(),
                            completed_capture_effect=lambda _: False)
        x = input_tensor('x', (8,17))
        y = input_tensor('y', (8,17))
        node = select(arange(8).reshape(8,1).eq(0), x, y)
        self.assertIsNone(private_select.lower(d,node,(),1,None,[]))
        d.materialized = {x:(0,'f32'),y:(4096,'f32')}
        varying = select(arange(17).eq(0),x,y)
        self.assertIsNone(private_select.lower(d,varying,(),1,None,[]))
        calculated = select(arange(8).reshape(8,1).eq(0),x.exp(),y)
        self.assertIsNone(private_select.lower(d,calculated,(),1,None,[]))
        d.filling_materialized.add(x)
        self.assertIsNone(private_select.lower(d,node,(),1,None,[]))

    def test_unfinished_effect_is_not_dropped(self):
        from types import SimpleNamespace
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        x = input_tensor('x',(8,17))
        y = input_tensor('y',(8,17))
        token = assertion(as_tensor(0,'i32'),as_tensor(True,'bool'),'select','private')
        node = select(arange(8).reshape(8,1).eq(0),after(token,x),y)
        d = SimpleNamespace(materialized={x:(0,'f32'),y:(4096,'f32')}, region_values={},
                            filling_materialized=set(), completed_capture_effect=lambda _:False)
        self.assertIsNone(private_select.lower(d,node,(),1,None,[]))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','LX2 worker required')
    def test_native_private_routing(self):
        import numpy as np
        from aks import bfloat16_dtype
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'private-select-cache')
        rng = np.random.default_rng(110105)
        for backend in ('c','llvm'):
            for dtype in ('f32','bf16','i32'):
                for groups, rows, columns in ((3,5,17),(8,4,64)):
                    with self.subTest(backend=backend,dtype=dtype,groups=groups):
                        kernel=graph(dtype,groups,rows,columns)
                        schedule=Schedule(matrix_engine='sve',tile=(1,64,1),workspace_reuse=True,state_rotation=True)
                        with patch.object(private_select,'lower',return_value=None):
                            before=compiler.build(kernel,backend=backend,schedule=schedule).native(compiler)
                        chosen,original=[],private_select.lower
                        def trace(*args):
                            result=original(*args)
                            if result is not None: chosen.append(result)
                            return result
                        with patch.object(private_select,'lower',trace):
                            after=compiler.build(kernel,backend=backend,schedule=schedule).native(compiler)
                        self.assertTrue(chosen)
                        storage=bfloat16_dtype() if dtype=='bf16' else ('f4' if dtype=='f32' else 'i4')
                        x=guarded_empty((groups,rows,columns),storage)
                        count=guarded_copy(np.array(0,'i4'))
                        offset=guarded_copy(np.array(0,'i4'))
                        outputs=[guarded_empty(x.array.shape,storage) for _ in range(2)]
                        scratch=[guarded_empty(e.workspace_bytes,'u1') for e in (before,after)]
                        calls=[e.prepare(x=x.array,count=count.array,offset=offset.array,
                                         outputs=(out.array,),workspace=ws.array)
                               for e,out,ws in zip((before,after),outputs,scratch)]
                        for start,trips in ((0,-1),(0,0),(0,1),(2,3),(-7,2),(2147483646,3),(-2147483648,2)):
                            offset.array[...],count.array[...]=start,trips
                            x.array[...]=rng.integers(-100,100,x.array.shape) if dtype=='i32' else rng.normal(0,.3,x.array.shape)
                            for ws in scratch: ws.array.fill(173)
                            for call in calls: call()
                            np.testing.assert_array_equal(outputs[0].array.view('u1'),outputs[1].array.view('u1'))
                            expected=kernel.interpret(x=x.array,count=count.array,offset=offset.array)[0]
                            np.testing.assert_array_equal(outputs[1].array,expected)
                            for guard in (x,count,offset,*outputs,*scratch):guard.check()

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','LX2 worker required')
    def test_all_bfloat_patterns(self):
        import numpy as np
        from aks import bfloat16_dtype
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'private-select-cache')
        kernel=graph('bf16',8,128,64,changing=False)
        data=guarded_copy(np.arange(65536,dtype='u2').view(bfloat16_dtype()).reshape(8,128,64))
        count=guarded_copy(np.array(1,'i4'))
        offset=guarded_copy(np.array(2,'i4'))
        schedule=Schedule(matrix_engine='sve',tile=(1,64,1),workspace_reuse=True,state_rotation=True)
        for backend in ('c','llvm'):
            with patch.object(private_select,'lower',return_value=None):
                before=compiler.build(kernel,backend=backend,schedule=schedule).native(compiler)
            after=compiler.build(kernel,backend=backend,schedule=schedule).native(compiler)
            outputs=[guarded_empty(data.array.shape,bfloat16_dtype()) for _ in range(2)]
            scratch=[guarded_empty(e.workspace_bytes,'u1') for e in (before,after)]
            for e,out,ws in zip((before,after),outputs,scratch):
                e.prepare(x=data.array,count=count.array,offset=offset.array,
                          outputs=(out.array,),workspace=ws.array)()
            np.testing.assert_array_equal(outputs[0].array.view('u2'),outputs[1].array.view('u2'))
            for guard in (data,count,offset,*outputs,*scratch):guard.check()


if __name__=='__main__':unittest.main()
