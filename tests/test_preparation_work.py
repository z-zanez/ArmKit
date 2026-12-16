"""Preparation provenance preserves total counts and emitted semantics."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from aks.lowering import Instruction as I, Value as V
from aks.lowered_work import count_operations
from aks.preparation_work import (mark, mark_declared, operation_keys, separate,
                                  aggregate, validate)


class PreparationWorkTests(unittest.TestCase):
    def test_marking_is_pure_and_leaves_control_contracts_unchanged(self):
        i=V('i','i64')
        block=[I('arm_stream',attrs={'shared_za':True},body=[
            I('for',attrs={'iv':i,'extent':3},body=[I('arm_store')])])]
        saved=deepcopy(block);tagged=mark(block)
        self.assertEqual(block,saved)
        self.assertEqual(tagged[0].attrs,{'shared_za':True})
        self.assertFalse(tagged[0].body[0].operand_preparation)
        self.assertTrue(tagged[0].body[0].body[0].operand_preparation)
        self.assertEqual(tagged,block)
        self.assertEqual(mark(tagged),tagged)

    def test_branch_projection_does_not_loosen_primary_work(self):
        flag=V('flag','bool')
        block=[I('if_values',args=(flag,),attrs={'results':(),'then_count':1},
                 body=mark([I('arm_add')])+[I('arm_add')])]
        report=separate(count_operations(block,count_key=operation_keys))
        original=count_operations(block)
        self.assertEqual(report['operations'],original['operations'])
        self.assertEqual(report['status'],'exact')
        self.assertEqual(report['operand_preparation']['operations'],
                         {'arm_add':dict(lower=0,upper=1)})

    def test_correlated_loops_count_both_projections_with_same_scan_budget(self):
        i,j=V('i','i64'),V('j','i64')
        body=[I('for',attrs={'iv':i,'extent':11},body=[
            I('for',attrs={'iv':j,'extent':i},body=mark([I('arm_add')]))])]
        ordinary=count_operations(body)
        attributed=separate(count_operations(body,count_key=operation_keys))
        self.assertEqual(ordinary,{k:v for k,v in attributed.items() if k!='operand_preparation'})
        self.assertEqual(attributed['operand_preparation']['operations'],
                         {'arm_add':dict(lower=55,upper=55)})

    def test_declared_ranges_and_empty_loops(self):
        block=[I('a'),I('b'),I('c')]
        marked=mark_declared(block,[SimpleNamespace(start=1,stop=3)])
        self.assertFalse(marked[0].operand_preparation)
        self.assertTrue(marked[1].operand_preparation)
        with self.assertRaisesRegex(ValueError,'setup'):
            mark_declared(block,[SimpleNamespace(start=1,stop=4)])
        report=separate(count_operations([I('for',attrs={'iv':V('i','i64'),'extent':0},
                                            body=mark([I('arm_add')]))],count_key=operation_keys))
        self.assertEqual(report['operand_preparation']['operations'],{})

    def test_standalone_projection_and_grid_cost_validation(self):
        block=[I('for',attrs={'iv':V('i','i64'),'extent':5},body=[I('arm_add')])]
        stage=separate(count_operations(block,count_key=lambda ins:operation_keys(ins,standalone=True)))
        stage['role']='prepare'
        work=dict(operations=stage['operations'],stages=[stage],
                  operand_preparation=aggregate([stage]))
        self.assertEqual(validate(work),dict(operand_preparation_leaf_work=5))
        bad=deepcopy(work);bad['operand_preparation']['operations']['arm_add']['upper']=6
        with self.assertRaisesRegex(ValueError,'preparation'):
            validate(bad)
        bad=deepcopy(work);bad['operand_preparation']['complete_preparation_cost']=True
        with self.assertRaisesRegex(ValueError,'preparation'):
            validate(bad)
        self.assertIsNone(validate(dict(operations={},stages=[])))

    def test_provenance_cannot_change_outline_function_sharing(self):
        from aks.outline_reuse import pattern
        block=I('arm_stream',body=[I('constant',V('n','i64'),attrs={'value':7}),I('arm_store')])
        changed=I('arm_stream',body=mark(block.body))
        self.assertEqual(pattern(block),pattern(changed))

    def test_provenance_preserves_checked_reference_schema(self):
        from aks.reference_memory import validate_instruction
        ins=I('reference_vector_read', V('v','vf32'),
              (V('p','vpred'),V('offsets','vi32'),V('fallback','vf32')),
              {'input':0,'storage':'bf16'})
        tagged=mark([ins])[0]
        self.assertEqual(validate_instruction(tagged),validate_instruction(ins))
        self.assertEqual(tagged.attrs,ins.attrs)
        self.assertEqual(tagged,ins)
        self.assertTrue(tagged.operand_preparation)

    def test_compilation_cache_clone_keeps_detached_provenance(self):
        from aks.compilation_reuse import clone_program
        from aks.lowering import LoopProgram
        from aks import Kernel,Schedule,input_tensor
        program=LoopProgram(Kernel('clone',input_tensor('a',(1,))),Schedule(),
                            mark([I('arm_store',attrs={'workspace':0})]),0)
        cloned=clone_program(program)
        self.assertTrue(cloned.body[0].operand_preparation)
        cloned.body[0].attrs['workspace']=8
        self.assertEqual(program.body[0].attrs['workspace'],0)
