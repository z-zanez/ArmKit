"""Private scalar facts survive only proven byte- and path-safe accesses."""
from copy import deepcopy
import unittest
from aks.lowered_work import count_operations
from aks.lowering import Instruction as I, Value as V
from aks.work_memory import MemoryFacts


def c(name, value, dtype='i64'):
    result=V(name,dtype)
    return result,I('constant',result,attrs={'value':value})


def probe(address, expected, dtype='i32'):
    loaded,flag=V('loaded',dtype),V('flag','bool')
    return [I('workspace_load',loaded,(address,)),I('eq',flag,(loaded,expected)),
            I('if',args=(flag,),body=[I('arm_load')])]


class WorkMemoryTests(unittest.TestCase):
    def setup_code(self):
        address,ca=c('address',128)
        value,cv=c('value',7,'i32')
        return address,value,[ca,cv,I('workspace_store',args=(address,value))]

    def reads(self,block,**kwargs):
        report=count_operations(block,_workspace=(1024,64),**kwargs)
        self.assertIsNotNone(report['operations'],report)
        return report['operations'].get('arm_load',dict(lower=0,upper=0))

    def test_exact_store_load_and_metadata_coordinate(self):
        address,value,block=self.setup_code()
        block+=probe(address,value)
        self.assertEqual(self.reads(block),dict(lower=1,upper=1))
        self.assertEqual(count_operations(block)['operations']['arm_load'],dict(lower=0,upper=1))
        zero,cz=c('zero',0)
        coord,loaded,limit=V('coord','i32'),V('read','i32'),V('limit','i32')
        flag=V('ok','bool')
        block=[block[0],cz,I('load',coord,(zero,),{'input':0}),
               I('workspace_store',args=(address,coord)),I('workspace_load',loaded,(address,)),
               I('constant',limit,attrs={'value':8}),I('lt',flag,(loaded,limit)),
               I('if',args=(flag,),body=[I('arm_load')])]
        self.assertEqual(self.reads(block,scalar_inputs={0:(0,7)}),dict(lower=1,upper=1))
        self.assertEqual(self.reads(block),dict(lower=0,upper=1))

    def test_overlapping_scalar_bytes_and_different_types_invalidate(self):
        for offset,dtype in ((128,'i32'),(129,'bool'),(124,'i64'),(128,'f32')):
            address,value,block=self.setup_code()
            other,co=c('other',offset);unknown=V('unknown',dtype)
            block += [co,I('workspace_store',args=(other,unknown)),*probe(address,value)]
            self.assertEqual(self.reads(block),dict(lower=0,upper=1),(offset,dtype))
        address,value,block=self.setup_code()
        block+=probe(address,V('expected','i64'),'i64')
        self.assertEqual(self.reads(block),dict(lower=0,upper=1))

    def test_disjoint_write_preserves_and_unknown_write_discards(self):
        for offset in (0,132,512):
            address,value,block=self.setup_code();other,co=c('other',offset)
            block += [co,I('workspace_store',args=(other,V('unknown','i32'))),*probe(address,value)]
            self.assertEqual(self.reads(block),dict(lower=1,upper=1))
        for write in (I('workspace_store',args=(V('dynamic','i64'),V('unknown','i32'))),
                      I('opaque_call'),I('workspace_begin',attrs={'buffer':128})):
            address,value,block=self.setup_code()
            self.assertEqual(self.reads(block+[write,*probe(address,value)]),dict(lower=0,upper=1))

    def test_vector_store_uses_element_units_and_full_possible_width(self):
        for offset,expected in ((16,1),(17,0),(32,0),(33,1)):
            address,value,block=self.setup_code()
            other,co=c('other',offset)
            block += [co,I('arm_workspace_store',args=(V('mask','vpred'),other,V('data','vf32'))),
                      *probe(address,value)]
            self.assertEqual(self.reads(block),dict(lower=expected,upper=1),offset)

    def test_conditional_writes_join_and_do_not_escape_other_arm(self):
        for flag,expected in ((True,0),(False,1),(None,None)):
            address,value,block=self.setup_code()
            condition=V('condition','bool');other,co=c('other',9,'i32')
            block.append(co)
            if flag is not None:block.append(I('constant',condition,attrs={'value':flag}))
            block += [I('if',args=(condition,),body=[I('workspace_store',args=(address,other))]),
                      *probe(address,value)]
            self.assertEqual(self.reads(block),dict(lower=expected or 0,upper=int(expected!=0)))
        address,value,block=self.setup_code()
        condition=V('condition','bool')
        block += [I('if_values',args=(condition,),attrs={'results':(),'then_count':1},
                    body=[I('workspace_store',args=(address,value)),I('workspace_store',args=(address,value))]),
                  *probe(address,value)]
        self.assertEqual(self.reads(block),dict(lower=1,upper=1))

    def test_zero_single_and_repeated_loops(self):
        for trips in (0,1,5):
            address,value,block=self.setup_code()
            other,co=c('other',9,'i32');iv=V('i','i64')
            block += [co,I('for',attrs={'iv':iv,'extent':trips},body=[I('workspace_store',args=(address,other))]),
                      *probe(address,other)]
            self.assertEqual(self.reads(block),dict(lower=int(trips>0),upper=int(trips>0)))
        address,value,block=self.setup_code()
        other,co=c('other',9,'i32')
        body=[*probe(address,value),I('workspace_store',args=(address,other))]
        block += [co,I('for',attrs={'iv':V('i','i64'),'extent':4},body=body)]
        # Only the first iteration has value 7; do not reuse that entry fact.
        bounds=self.reads(block)
        self.assertLessEqual(bounds['lower'],1);self.assertGreaterEqual(bounds['upper'],1)

    def test_unknown_loop_trip_count_retains_zero_trip_possibility(self):
        address,value,block=self.setup_code();other,co=c('other',9,'i32')
        block += [co,I('for',attrs={'iv':V('i','i64'),'extent':V('n','i64')},
                       body=[I('workspace_store',args=(address,other))]),*probe(address,value)]
        self.assertEqual(self.reads(block),dict(lower=0,upper=1))

    def test_loop_disjoint_writes_and_scoped_metadata_remain_known(self):
        address,value,block=self.setup_code()
        base,cb=c('base',256);step,cs=c('step',4)
        iv,term,dest=V('i','i64'),V('term','i64'),V('dest','i64')
        body=[I('mul',term,(iv,step)),I('add',dest,(base,term)),
              I('workspace_store',args=(dest,value)),*probe(address,value)]
        block += [cb,cs,I('for',attrs={'iv':iv,'extent':8},body=body)]
        self.assertEqual(self.reads(block),dict(lower=8,upper=8))
        # A one-iteration setup loop may initialize metadata used by later loops.
        address,value,initial=self.setup_code()
        block=initial[:2]+[I('for',attrs={'iv':iv,'extent':1},body=initial[2:]),
                           I('for',attrs={'iv':V('j','i64'),'extent':8},body=probe(address,value))]
        self.assertEqual(self.reads(block),dict(lower=8,upper=8))

    def test_nested_conditional_write_invalidates_outer_loop_fact(self):
        address,value,block=self.setup_code();other,co=c('other',9,'i32')
        nested=I('if',args=(V('flag','bool'),),body=[I('workspace_store',args=(address,other))])
        body=probe(address,value)+[I('for',attrs={'iv':V('j','i64'),'extent':2},body=[nested])]
        block += [co,I('for',attrs={'iv':V('i','i64'),'extent':5},body=body)]
        bounds=self.reads(block)
        self.assertEqual(bounds,dict(lower=0,upper=5))

    def test_region_memory_versions_and_unrecognized_effects(self):
        address,value,block=self.setup_code()
        block=block[:2]+[I('vector_phase',body=block[2:]),I('arm_stream',body=probe(address,value))]
        self.assertEqual(self.reads(block),dict(lower=1,upper=1))
        original=deepcopy(block)
        self.reads(block)
        self.assertEqual(block,original)

    def test_geometry_capacity_and_analysis_budget(self):
        for geometry in ((-1,64),(1024,0),(1024,257),(1024,17)):
            with self.assertRaises(ValueError):MemoryFacts(*geometry)
        address,value,block=self.setup_code()
        report=count_operations(block+probe(address,value),_workspace=(128,64))
        self.assertEqual(report['operations']['arm_load'],dict(lower=0,upper=1))
        memory=MemoryFacts(1024,64,cells={(128,'i32'):(7,7)},budget=[0])
        memory.before_loop([I('constant',value,attrs={'value':7})],{},{},lambda *args:None)
        self.assertFalse(memory.cells)

    def test_count_bounds_enclose_exhaustive_loop_mutations(self):
        from itertools import product
        for trips,first,replacement,conditional,write_first in product(
                range(5),(0,1,3),(0,2), (False,True),(False,True)):
            address,ca=c('address',128);value,cv=c('initial',first,'i32')
            update,cu=c('update',replacement,'i32');expected,ce=c('expected',first,'i32')
            iv,parity=V('i','i64'),V('parity','i64')
            two,ct=c('two',2);zero,cz=c('zero',0);condition=V('condition','bool')
            write=[I('workspace_store',args=(address,update))]
            if conditional:
                write=[I('rem',parity,(iv,two)),I('eq',condition,(parity,zero)),
                       I('if',args=(condition,),body=write)]
            read=probe(address,expected)
            body=write+read if write_first else read+write
            block=[ca,cv,cu,ce,ct,cz,I('workspace_store',args=(address,value)),
                   I('for',attrs={'iv':iv,'extent':trips},body=body)]
            actual=0;current=first
            for index in range(trips):
                changes=not conditional or index%2==0
                if write_first and changes:current=replacement
                actual+=int(current==first)
                if not write_first and changes:current=replacement
            bound=self.reads(block)
            self.assertLessEqual(bound['lower'],actual,(trips,first,replacement,conditional,write_first,bound))
            self.assertGreaterEqual(bound['upper'],actual,(trips,first,replacement,conditional,write_first,bound))
