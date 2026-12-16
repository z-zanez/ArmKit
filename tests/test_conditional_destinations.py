"""Branch results share the consumer's private slot without losing old states."""
from contextlib import contextmanager, ExitStack
from types import SimpleNamespace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, cond, for_loop, input_tensor, while_loop
from aks.conditional_destinations import resolve
from aks.ir import as_tensor
from aks.lowering import Value
from test_capture_reuse import capture_graph, program_for, inputs_for


@contextmanager
def preceding_scope():
    with patch('aks.conditional_destinations.resolve', return_value={}):
        yield


def coupled(kind='for', width=19):
    x, y = input_tensor('x', (width,)), input_tensor('y', (width,))
    steps, flag = input_tensor('steps', (), 'i32'), input_tensor('flag', (), 'bool')
    def choose(a, b, selected):
        return cond(selected, lambda u, v: (u*.5+v*.25, v*.5-u*.25),
                    lambda u, v: (u*.25-v*.5, v*.25+u*.5), captures=(a, b))
    if kind == 'for':
        result = for_loop(steps, (x, y), lambda i, a, b, f: choose(a,b,f), captures=(flag,))
    elif kind == 'while':
        result = while_loop(lambda i,a,b,n,f: i<n, (as_tensor(0,'i32'),x,y),
            lambda i,a,b,n,f: (i+1,*choose(a,b,f)), captures=(steps,flag))[1:]
    else:
        def update(i, a, b, selected):
            chosen = cond(selected,
                lambda u, v: cond(u.sum(0)>0,lambda p,q:p*.5+q*.25,
                                  lambda p,q:p*.25-q*.5,captures=(u,v)),
                lambda u,v:u*.5-v*.25,captures=(a,b))
            # The second state still reads both old states after the branch.
            return chosen, a*.25+b*.5
        result = for_loop(steps,(x,y),update,captures=(flag,))
    return Kernel('conditional_destination_'+kind,result)


def conditional_products(state, a, b, count, flag):
    for i in range(count):
        if flag:
            state = state * .5 + a @ b
        else:
            state = state * .25 - a @ b
    return state


class ConditionalDestinationTests(unittest.TestCase):
    def test_capture_regression_fixed_without_restoring_copies(self):
        for dtype in ('f32','i32'):
            for engine in ('scalar','sve'):
                for rotation in (False,True):
                    graph=capture_graph('if',dtype=dtype)
                    with preceding_scope(): old=program_for(graph,engine,True,rotation)
                    new=program_for(graph,engine,True,rotation)
                    self.assertLess(new.workspace_plan['original_bytes'],old.workspace_plan['original_bytes'])
                    self.assertLessEqual(new.workspace_bytes,old.workspace_bytes)
                    self.assertLess(len(new.workspace_plan['allocations']),len(old.workspace_plan['allocations']))

    def test_alias_types_and_inconsistent_rotation_fall_back(self):
        x=input_tensor('x',(19,)); flag=input_tensor('flag',(),'bool')
        output=cond(flag,lambda v:v*.5,lambda v:v+.25,captures=(x,))
        destination=input_tensor('next',(19,))
        driver=SimpleNamespace(schedule=Schedule(workspace_reuse=True),materialized={x:(0,'f32'),destination:(128,'f32')},
            workspace_rotations={},_conditional_destinations={output:destination})
        self.assertEqual(resolve(driver,output),{0:destination})
        driver.materialized[destination]=(0,'f32')
        self.assertEqual(resolve(driver,output),{})
        driver.materialized[destination]=(128,'f16')
        self.assertEqual(resolve(driver,output),{})
        driver.materialized[destination]=(128,'f32')
        phase=Value('phase','bool')
        driver.workspace_rotations={128:(0,phase)}
        self.assertEqual(resolve(driver,output),{})
        driver.workspace_rotations[0]=(128,phase)
        self.assertEqual(resolve(driver,output),{0:destination})


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm execution required')
class NativeConditionalDestinationTests(unittest.TestCase):
    def test_normal_jit_and_compiler_free_source_export(self):
        import numpy as np
        from aks import jit, load_function
        from aks.runtime import Compiler
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'conditional-destination-jit'
        compiler=Compiler(cache_dir=root/'cache')
        rng=np.random.default_rng(110431)
        arrays=dict(state=rng.normal(size=(5,9)).astype('f4'),
                    a=rng.normal(size=(5,13)).astype('f4'),
                    b=rng.normal(size=(13,9)).astype('f4'),
                    count=np.array(4,'i4'),flag=np.array(True))
        for backend in ('c','llvm'):
            forwarded=[]
            def record(driver,node,**kwargs):
                targets=resolve(driver,node,**kwargs)
                forwarded.extend(targets)
                return targets
            with ExitStack() as stack:
                old=stack.enter_context(jit(conditional_products,compiler=compiler,backend=backend))
                fn=stack.enter_context(jit(conditional_products,compiler=compiler,backend=backend))
                with preceding_scope():
                    reference=stack.enter_context(old.prepare(**arrays))
                with patch('aks.conditional_destinations.resolve',side_effect=record):
                    call=stack.enter_context(fn.prepare(**arrays))
                    self.assertTrue(forwarded,'ordinary JIT must exercise destination forwarding')
                    self.assertLessEqual(call.compiled.workspace_bytes,reference.compiled.workspace_bytes)
                    location=root/backend
                    call.compiled.export(location)
                    with patch.object(Compiler,'build',side_effect=AssertionError('AOT recompile')):
                        loaded=load_function(location)
                    try:
                        for count,flag in ((0,True),(-1,False),(1,False),(4,True)):
                            arrays['count'][...]=count;arrays['flag'][...]=flag
                            arrays['a'][...]=-arrays['a']
                            expected=reference().copy()
                            np.testing.assert_array_equal(call().view('u4'),expected.view('u4'))
                            with loaded.prepare(**arrays) as replay:
                                np.testing.assert_array_equal(replay().view('u4'),expected.view('u4'))
                    finally:
                        loaded.close()

    def test_replay_guards_and_old_state_observers(self):
        import numpy as np
        from aks import OperatorBundle,export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'conditional-destinations'
        compiler=Compiler(cache_dir=root/'cache')
        fixtures=[capture_graph('if',dtype=dt) for dt in ('f32','i32')]+[coupled(kind) for kind in ('for','while','nested')]
        for backend in ('c','llvm'):
            for engine in ('scalar','sve'):
                for rotation in (False,True):
                    for index,graph in enumerate(fixtures):
                        schedule=Schedule(matrix_engine=engine,workspace_reuse=True,state_rotation=rotation,
                            tile=(1,16,1) if engine=='sve' else (16,32,32))
                        with preceding_scope():old=compiler.build(graph,backend=backend,schedule=schedule)
                        new=compiler.build(graph,backend=backend,schedule=schedule)
                        self.assertLessEqual(new.workspace_bytes,old.workspace_bytes)
                        location=root/f'{backend}-{engine}-{rotation}-{index}'
                        bundle=export_bundle(new,location)
                        with patch.object(Compiler,'build',side_effect=AssertionError('recompile')):
                            loaded=OperatorBundle(bundle).load()
                        scratch=guarded_empty((new.workspace_bytes,),'u1')
                        outputs=tuple(guarded_empty(n.shape,n.dtype.numpy_name) for n in graph.outputs)
                        for count,selected in ((0,True),(-1,False),(1,True),(4,False),(7,True)):
                            if index<2:arrays=inputs_for(graph,count,0,selected)
                            else:arrays=dict(x=np.arange(-9,10,dtype='f4')[::-1]/8,
                                             y=np.arange(19,dtype='f4')/16,
                                             steps=np.array(count,'i4'),flag=np.array(selected))
                            expected=graph.interpret(**{k:v.copy() for k,v in arrays.items()})
                            for exe in (old,new,loaded):
                                if exe is old:actual=exe(**arrays)
                                else:actual=exe(**arrays,outputs=tuple(o.array for o in outputs),workspace=scratch.array)
                                for a,b in zip(actual,expected):np.testing.assert_array_equal(a,b)
                                scratch.check()
                                for output in outputs:output.check()
                        print('CONDITIONAL_DESTINATION_PASS',backend,engine,rotation,index,flush=True)
