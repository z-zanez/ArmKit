"""Predicate facts tighten work bounds without changing emitted code."""
from itertools import product
import unittest
from aks.lowered_work import _predicate_truth, count_operations
from aks.lowering import Instruction as I, Value as V

from aks import Buffer, load_block, store_block

def full_snapshot_product(a:Buffer,b:Buffer,out:Buffer):
    left=load_block(a,(0,0),a.shape)
    right=load_block(b,(0,0),b.shape)
    store_block(out,(0,0),left@right)

class PredicateWorkTests(unittest.TestCase):
    def test_real_snapshot_lowering_tightens_bounds_without_source_changes(self):
        from dataclasses import replace
        from unittest.mock import patch
        from aks import ExecutionResources,Schedule,TensorType,jit
        from aks.compilation_reuse import arm_program
        from aks.lowered_work import emission_work
        from aks.arm_codegen import ArmCEmitter,ArmLLVMEmitter
        from test_candidate_plan_reuse import compiler
        from test_fp32_stream_policy import TARGET
        for bits in (128,256,512):
            target=replace(TARGET,sve_bits=bits,sme_bits=bits)
            lanes=bits//32
            types=tuple(TensorType(s) for s in ((2*lanes,64),(64,4*lanes+1),(2*lanes,4*lanes+1)))
            for backend,emitter in (('c',ArmCEmitter),('llvm',ArmLLVMEmitter)):
                comp=compiler()
                with jit(full_snapshot_product,compiler=comp,
                         resources=ExecutionResources(target,2,768<<10),backend=backend) as fn:
                    bound,_,_=fn._bind_artifact(types,{})
                    graph,_=fn._trace_bound(bound)
                    schedule=Schedule(matrix_engine='sme',tile=(lanes,2*lanes,32),workspace_reuse=True)
                    program=arm_program(comp,graph,backend,schedule,target)
                    current=emission_work(program,backend)
                    source=emitter().emit(program)
                    with patch('aks.lowered_work._predicate_truth',return_value=None):
                        previous=emission_work(program,backend)
                        self.assertEqual(emitter().emit(program),source)
                    self.assertIsNotNone(current['operations'])
                    changes=0
                    for name in current['operations'].keys()|previous['operations'].keys():
                        a=current['operations'].get(name,dict(lower=0,upper=0))
                        b=previous['operations'].get(name,dict(lower=0,upper=0))
                        self.assertGreaterEqual(a['lower'],b['lower'],(bits,backend,name))
                        if b['upper'] is not None:self.assertLessEqual(a['upper'],b['upper'],(bits,backend,name))
                        changes+=a!=b
                    self.assertGreater(changes,0,(bits,backend))

    def test_prefix_boolean_bounds_enclose_explicit_lanes(self):
        a,b=V('a','i64'),V('b','i64')
        pa,pb,pg,p,out=(V(n,'vpred') for n in ('pa','pb','pg','p','out'))
        flag=V('flag','bool')
        for lanes in (4,8,16):
            intervals=[(-3,0),(-1,1),(0,0),(1,1),(1,lanes+5),(lanes,lanes+7)]
            for left,right in product(intervals,repeat=2):
                for op in ('and','or','not','select'):
                    known={a:left,b:right,pa:None,pb:None,pg:None,p:None,out:None,flag:(0,1)}
                    definitions={pa:I('arm_predicate',pa,(a,)),
                                 pb:I('arm_predicate',pb,(b,)),
                                 pg:I('arm_full_predicate',pg)}
                    if op in ('and','or'):
                        definitions[out]=I('arm_logical_'+op,out,(pg,pa,pb))
                    elif op=='not':
                        definitions[out]=I('arm_logical_not',out,(pa,pb))
                    else:definitions[out]=I('select',out,(flag,pa,pb))
                    result=_predicate_truth(out,known,definitions)
                    if result is None:continue
                    for x,y in product(range(left[0],left[1]+1),range(right[0],right[1]+1)):
                        av=[i<x for i in range(lanes)];bv=[i<y for i in range(lanes)]
                        possibilities=([av,bv] if op=='select' else
                            [[l and r if op=='and' else l or r if op=='or' else l and not r
                              for l,r in zip(av,bv)]])
                        for mask in possibilities:
                            self.assertEqual(result,(int(any(mask)),)*2,(lanes,left,right,op))

    def test_unknown_holes_and_masked_logic(self):
        empty,full,data,out=(V(n,'vpred') for n in ('empty','full','data','out'))
        zero=V('zero','i64')
        known={zero:(0,0),empty:None,full:None,data:None,out:None}
        definitions={empty:I('arm_predicate',empty,(zero,)),
                     full:I('arm_full_predicate',full)}
        for op,args,expected in (
            ('arm_logical_and',(full,empty,data),(0,0)),
            ('arm_logical_or',(full,full,data),(1,1)),
            ('arm_logical_or',(empty,full,data),(0,0)),
            ('arm_logical_not',(full,empty),(1,1)),
            ('arm_logical_not',(data,data),(0,0)),
            ('arm_logical_and',(full,full,data),None),
            ('arm_logical_not',(full,data),None)):
            definitions[out]=I(op,out,args)
            self.assertEqual(_predicate_truth(out,known,definitions),expected)

    def test_control_scope_unknown_types_and_scan_budget(self):
        count=V('n','i64');pg=V('pg','vpred')
        defs={pg:I('arm_predicate',pg,(count,))}
        self.assertIsNone(_predicate_truth(pg,{count:(8,8)},defs))
        self.assertIsNone(_predicate_truth(pg,{pg:None},defs))
        for dtype in ('vpred16','vpred64','vpred8'):
            value=V('p',dtype)
            self.assertIsNone(_predicate_truth(value,{value:None,count:(8,8)},
                                              {value:I('arm_predicate',value,(count,))}))
        known={pg:None,count:(8,8)}
        first=pg
        for i in range(100):
            current=V('q'+str(i),'vpred')
            defs[current]=I('arm_logical_and',current,(first,first,first))
            known[current]=None;first=current
        self.assertIsNone(_predicate_truth(first,known,defs))

    def test_loop_activity_is_exact_and_unknown_data_remains_bounded(self):
        n,step,iv,offset,remaining=(V(s,'i64') for s in ('n','step','i','offset','remaining'))
        pg=V('pg','vpred');flag=V('flag','bool')
        body=[I('mul',offset,(iv,step)),I('sub',remaining,(n,offset)),
              I('arm_predicate',pg,(remaining,)),I('arm_any',flag,(pg,)),
              I('if',args=(flag,),body=[I('arm_store')])]
        block=[I('constant',n,attrs={'value':32}),I('constant',step,attrs={'value':16}),
               I('for',attrs={'iv':iv,'extent':2},body=body)]
        report=count_operations(block)
        self.assertEqual(report['operations']['arm_store'],dict(lower=2,upper=2))
        self.assertEqual(report['status'],'exact')
        block[0]=I('constant',n,attrs={'value':0})
        report=count_operations(block)
        self.assertNotIn('arm_store',report['operations'])
        data=V('external_predicate','vpred')
        report=count_operations([I('arm_any',flag,(data,)),
                                 I('if',args=(flag,),body=[I('arm_store')])])
        self.assertEqual(report['operations']['arm_store'],dict(lower=0,upper=1))

    def test_analysis_does_not_mutate_program(self):
        from copy import deepcopy
        n=V('n','i64');pg=V('pg','vpred');flag=V('flag','bool')
        block=[I('constant',n,attrs={'value':16}),I('arm_predicate',pg,(n,)),
               I('arm_any',flag,(pg,)),I('if',args=(flag,),body=[I('arm_store')])]
        original=deepcopy(block)
        count_operations(block)
        self.assertEqual(block,original)
