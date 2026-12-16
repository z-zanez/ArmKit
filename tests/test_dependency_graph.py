import unittest
from unittest.mock import patch

import numpy as np

from aks import plan_dependencies
from aks.graph import _overlap, _TooHardError
from aks.pool import PoolError
import test_managed_sequence as fixtures


class DependencyGraphTests(unittest.TestCase):
    def setup_calls(self):
        fixture=fixtures.ManagedSequenceTests()
        self.addCleanup(fixture.doCleanups)
        pool,state,exe,left=fixture.fixture('static')
        right=exe.prepare_launch(a=left.inputs[0],b=left.inputs[1])
        join=fixture.serial(state).prepare(x=left.outputs[0])
        return fixture,pool,state,exe,left,right,join

    def test_independent_branches_and_join_are_inferred(self):
        _,pool,state,exe,left,right,tail=self.setup_calls()
        plan=pool.prepare_graph((left,tail,right))
        self.assertEqual(plan.dependency_plan.stages,((0,2),(1,)))
        self.assertEqual(plan.stages,((left,right),(tail,)))
        self.assertEqual(plan.policies,('dynamic','caller'))
        self.assertEqual(plan.calls,(left,right,tail))
        self.assertEqual(plan.original_calls,(left,tail,right))
        self.assertIs(plan.outputs[1][0],tail.outputs[0])
        self.assertEqual(plan.dependency_plan.to_dict()['edges'],[
            dict(source=0,target=1,reasons=['read-after-write'])])
        with patch.object(pool,'_acquire_borrow',wraps=pool._acquire_borrow) as borrow:
            self.assertIs(plan(),plan.outputs)
        self.assertEqual(borrow.call_count,1)
        roles=[v[0] for v in state['events']]
        self.assertEqual(roles,['prepare']*(2*len(exe._shared[1]))+['compute']*(2*len(exe.children))+['serial'])

    def test_write_hazards_and_scratch_reuse_preserve_order(self):
        fixture,pool,state,exe,left,_,tail=self.setup_calls()
        writer=fixture.serial(state).prepare(x=tail.outputs[0],outputs=(left.outputs[0],))
        plan=plan_dependencies((left,tail,writer))
        self.assertEqual(plan.stages,((0,),(1,),(2,)))
        reasons={(e.source,e.target):e.reasons for e in plan.edges}
        self.assertIn('write-after-write',reasons[0,2])
        self.assertIn('write-after-read',reasons[1,2])
        shared=exe.prepare_launch(a=left.inputs[0],b=left.inputs[1],workspace=left.workspace)
        plan=pool.prepare_graph((left,shared))
        self.assertEqual(plan.dependency_plan.stages,((0,),(1,)))
        self.assertEqual(plan.dependency_plan.edges[0].reasons,('workspace-reuse',))
        plan()

    def test_explicit_order_and_cycles(self):
        _,pool,_,_,left,right,tail=self.setup_calls()
        graph=pool.prepare_graph((left,right),dependencies=((1,0),(1,0)),policy='static')
        self.assertEqual(graph.dependency_plan.stages,((1,),(0,)))
        self.assertEqual(graph.policies,('static','static'))
        graph()
        with self.assertRaisesRegex(ValueError,'cycle'):
            pool.prepare_graph((left,tail),dependencies=((1,0),))
        with self.assertRaisesRegex(ValueError,'cycle'):
            pool.prepare_graph((left,right),dependencies=((1,0),(0,1)))
        for edge in ((True,0),(0,9),(0,0),('0',1),(0,),None):
            with self.assertRaises(ValueError): plan_dependencies((left,right),dependencies=(edge,))
        with self.assertRaises(ValueError): pool.prepare_graph((left,),policy='wrong')
        with self.assertRaises(TypeError): plan_dependencies((object(),))

    def test_repeated_empty_and_strided_views(self):
        fixture,pool,state,_,left,_,_=self.setup_calls()
        repeated=pool.prepare_graph((left,left))
        self.assertEqual(repeated.dependency_plan.stages,((0,),(1,)))
        self.assertIn('repeated-call',repeated.dependency_plan.edges[0].reasons)
        repeated()
        storage=np.zeros((33,34),'i4')
        exe=fixture.serial(state)
        exe.metadata={'metadata':{'abi':3}}
        first=exe.prepare(x=np.ones((33,17),'i4'),outputs=(storage[:,::2],))
        second=exe.prepare(x=np.ones((33,17),'i4'),outputs=(storage[:,1::2],))
        self.assertEqual(plan_dependencies((first,second)).stages,((0,1),))
        empty=pool.prepare_graph(())
        self.assertEqual(empty.dependency_plan.to_dict(),dict(count=0,stages=[],edges=[]))
        self.assertEqual(empty(),())

    def test_bounded_alias_fallback(self):
        storage=np.zeros(20)
        self.assertFalse(_overlap(storage[::2],storage[1::2]))
        self.assertTrue(_overlap(storage,storage[::-1]))
        with patch('aks.graph.np.shares_memory',side_effect=_TooHardError('budget')):
            self.assertTrue(_overlap(storage[::2],storage[1::2]))
            self.assertFalse(_overlap(storage,np.zeros(20)))
        self.assertFalse(_overlap(storage[:0],storage))

    def test_metadata_claims_failure_and_foreign_pool(self):
        fixture,pool,state,_,left,right,tail=self.setup_calls()
        plan=pool.prepare_graph((left,right,tail))
        with left._guard._claim(),self.assertRaisesRegex(RuntimeError,'already in use'): plan()
        shape=left.inputs[0].shape
        left.inputs[0].shape=(9,33)
        with self.assertRaisesRegex(ValueError,'metadata'): plan()
        left.inputs[0].shape=shape
        state['failure']='prepare'
        with self.assertRaises(PoolError): plan()
        self.assertTrue(all(v[0]=='prepare' for v in state['events']))
        state['failure']=None
        plan()
        other,_,_,_=fixture.fixture()
        with self.assertRaisesRegex(ValueError,'same pool'): other.prepare_graph((left,))
        pool.close()
        with self.assertRaisesRegex(RuntimeError,'closed'): plan()

    def test_global_tensor_workspace_alias_rejected(self):
        fixture,_,state,_,left,_,_=self.setup_calls()
        size=left.workspace.nbytes//4
        illegal=fixture.serial(state,(size,)).prepare(x=left.workspace.view('i4')[:size])
        with self.assertRaisesRegex(ValueError,'workspace'): plan_dependencies((left,illegal))


if __name__=='__main__': unittest.main()
