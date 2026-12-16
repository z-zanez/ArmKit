"""Export searches retain effect barriers while passing private index reads."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import os
import unittest

from aks import Buffer, Schedule, arange, constant_table, input_tensor, kernel, load_block, select, store_block
from aks.epilogue_dependencies import independent_expression, private_indexed_operand


def nested_maximum(q: Buffer, k: Buffer, v: Buffer, output: Buffer, trips):
    dimension=q.shape[1]
    flat=load_block(q,(0,0),q.shape).reshape(q.shape[0]*dimension)
    state=constant_table((-1.e30,)).broadcast_to((q.shape[0],))
    denominator=constant_table((0.,)).broadcast_to((q.shape[0],))
    accumulator=constant_table((0.,)).broadcast_to((q.shape[0]*dimension,))
    parts=(q.extent(0)+31)//32
    for iteration in range(trips):
        key=load_block(k,(0,0),k.shape)
        value=load_block(v,(0,0),v.shape)
        for part in range(parts):
            index=part*32+arange(32)
            query=flat.gather(part*(32*dimension)+arange(32*dimension)).reshape(32,dimension)
            score=(key@query.T)*.125
            valid=arange(k.shape[0]).reshape(k.shape[0],1)<k.extent(0)
            score=select(valid,score,-1.e30)
            previous=state.gather(index).reshape(1,32)
            maximum=score.max(0,keepdims=True)
            merged=select(previous>maximum,previous,maximum)
            correction=(previous-merged).exp()
            probability=(score-merged).exp()
            total=denominator.gather(index)*correction.reshape(32)+probability.sum(0).reshape(32)
            flat_index=part*(32*dimension)+arange(32*dimension)
            result=accumulator.gather(flat_index).reshape(32,dimension)*correction.T+probability.T@value
            state=state.scatter(index,merged.reshape(32))
            accumulator=accumulator.scatter(flat_index,result.reshape(32*dimension))
            denominator=denominator.scatter(index,total)
    normalizer=select(denominator>0.,denominator,1.)
    store_block(output,(0,0),accumulator.reshape(q.shape[0],dimension)/normalizer.reshape(q.shape[0],1))


@contextmanager
def previous_frontier():
    # Restore the old search barrier without changing completed expressions.
    import aks.epilogue_dependencies as dependency
    with patch('aks.column_export.lower',return_value=None),patch.object(dependency,'independent_expression',side_effect=lambda driver,node,pending:node.op in {'input','constant','arange'}):
        yield


class IndependentReadTests(unittest.TestCase):
    def test_only_bound_private_sources_and_completed_tokens_are_passable(self):
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        value=input_tensor('value',(32,))
        driver=SimpleNamespace(materialized={value:(0,'f32')},region_values={},filling_materialized=set())
        read=value.gather(arange(16))
        self.assertTrue(independent_expression(driver,read,set()))
        self.assertTrue(private_indexed_operand(driver,read.reshape(4,4).T,set()))
        self.assertFalse(private_indexed_operand(driver,value,set()))
        self.assertFalse(private_indexed_operand(driver,read,{value}))
        self.assertFalse(independent_expression(driver,read,{value}))
        driver.filling_materialized.add(value)
        self.assertFalse(independent_expression(driver,read,set()))
        driver.filling_materialized.clear()
        token=assertion(as_tensor(0,'i32'),input_tensor('ok',(),'bool'),'pending','test')
        self.assertFalse(independent_expression(driver,after(token,read),set()))
        driver.materialized[token]=(128,'i32')
        self.assertFalse(independent_expression(driver,after(token,read),{token}))
        self.assertTrue(independent_expression(driver,after(token,read),set()))

    def test_nested_export_is_selected(self):
        from aks.arm_pipeline import shared_task_program
        from aks.block_policy import DEFAULT_POLICY
        from aks.source_memory import buffer_input
        from aks.vector_phases import walk
        from test_auto_schedule import TARGET
        graph=kernel(nested_maximum).trace(buffer_input('q',(64,16)),buffer_input('k',(19,16)),
            buffer_input('v',(19,16)),buffer_input('output',(64,16)),input_tensor('trips',(),'i32'))
        schedule=Schedule(matrix_engine='sme',workspace_reuse=True,state_rotation=True,
                          _block_policy=DEFAULT_POLICY,_block_automatic=True)
        with previous_frontier():old=shared_task_program(graph,schedule,TARGET)
        new=shared_task_program(graph,schedule,TARGET)
        self.assertFalse(any(i.attrs.get('column_export') for i in walk(old.body)))
        self.assertTrue(any(i.attrs.get('column_export') for i in walk(new.body)))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled LX2 required')
class NativeIndependentReadTests(unittest.TestCase):
    def test_nested_replay_tails_and_fresh_inputs(self):
        import numpy as np
        from aks import jit
        from aks.runtime import Compiler
        from contextlib import ExitStack
        rng=np.random.default_rng(26110214)
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'independent-reads')
        for backend in ('c','llvm'):
            for rows,width in ((3,7),(19,16),(33,19)):
                q=rng.normal(0,.2,(64,width)).astype('f4')
                k=rng.normal(0,.2,(rows,width)).astype('f4')
                v=rng.normal(0,.2,(rows,width)).astype('f4')
                owners=[np.full(64*width+32,1234.,'f4') for _ in range(2)]
                outputs=[a[16:-16].reshape(64,width) for a in owners]
                for trips in (0,1,3):
                    q[...]=rng.normal(0,.2,q.shape)
                    with ExitStack() as stack:
                        calls=[]
                        for active,out in zip((False,True),outputs):
                            fn=stack.enter_context(jit(nested_maximum,compiler=compiler,backend=backend))
                            if active:built=fn.compile(q,k,v,out,trips)
                            else:
                                with previous_frontier():built=fn.compile(q,k,v,out,trips)
                            calls.append(stack.enter_context(built.prepare(q,k,v,out,trips)))
                        for replay in range(2):
                            for call in calls:call()
                            np.testing.assert_array_equal(outputs[0].view('u4'),outputs[1].view('u4'))
                            scores=q.astype('f8')@k.astype('f8').T*.125
                            probabilities=np.exp(scores-scores.max(1,keepdims=True))
                            expected=(probabilities/probabilities.sum(1,keepdims=True))@v.astype('f8') if trips else np.zeros_like(outputs[1])
                            np.testing.assert_allclose(outputs[1],expected,rtol=3e-5,atol=1e-7)
                            for owner in owners:
                                np.testing.assert_array_equal(owner[:16],1234.)
                                np.testing.assert_array_equal(owner[-16:],1234.)


if __name__=='__main__':unittest.main()
