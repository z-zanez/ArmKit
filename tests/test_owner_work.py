"""Preparation counts agree with the actual generated owner dispatcher."""
from dataclasses import replace
import ctypes
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from aks.execution_bounds import grid_execution_bounds
from aks.grid_partitioned_owner import partition
from aks.grid_shared_domain import source
from aks.grid_shared_packing import SharedGridPacking
from aks.lowered_work import _grid_programs, grid_work, program_work
from aks.lowering import Instruction as I, Value as V
from test_auto_schedule import TARGET


def fixture():
    def program(op):
        return NS(kernel=NS(inputs=(),outputs=()),setup=(),body=(I(op),),workspace_bytes=0)
    reads=(NS(grid=(3,),axes=(1,),iteration=False,bytes=64,base=0,trips=1,layout=None),
           NS(grid=(3,4),axes=(1,),iteration=True,bytes=64,base=64,trips=4,layout=None))
    return SharedGridPacking((9,3),reads,(program('arm_load'),program('arm_store')),
        program('arm_mopa'),0,1024,(1,),320)


class OwnerWorkTests(unittest.TestCase):
    def test_partition_repeats_preparation_but_not_consumers(self):
        for parts in (1,2,3,4):
            plan=fixture()
            if parts>1:plan=partition(plan,0,parts)
            with self.subTest(parts=parts):
                stages=_grid_programs(None,None,None,None,plan,TARGET,'c',plan.grid)
                self.assertEqual([s[2] for s in stages], [3*parts,12*parts,27])
                self.assertEqual(sum(s[2] for s in stages if s[0]=='prepare'),
                                 plan.resources(4)['preparation_tasks'])
                self.assertEqual(stages[1][3],4)
                self.assertEqual(stages[1][4],{'_aks_grid_id_1':3,'_aks_shared_iteration':4})
                with patch('aks.lowered_work._emission_program',side_effect=lambda p,*a,**kw:p):
                    counted=grid_execution_bounds(None,None,None,None,plan,TARGET,'c',plan.grid)
                self.assertEqual(counted['operations'],{
                    'arm_load':dict(lower=3*parts,upper=3*parts),
                    'arm_store':dict(lower=12*parts,upper=12*parts),
                    'arm_mopa':dict(lower=27,upper=27)})
                full=grid_work(None,None,None,None,plan,TARGET,'c',plan.grid)
                self.assertEqual(full['operations'],counted['operations'])

    def test_repeated_coordinate_sum_preserves_the_original_domain(self):
        zero,n,wide=V('offset','i64'),V('n','i32'),V('wide','i64')
        program=NS(kernel=NS(inputs=(NS(attr=lambda name:'_aks_grid_id_1'),)),setup=(),body=(
            I('constant',zero,(),{'value':0}),I('load',n,(zero,),{'input':0}),
            I('cast',wide,(n,)),I('for',None,(),{'iv':V('i','i64'),'extent':wide},[I('arm_load')])))
        for parts in (1,2,3,4):
            report=program_work(program,grid=(9,3),invocations=3*parts,
                coordinate_domain={'_aks_grid_id_1':3},coordinate_repetitions=parts)
            self.assertEqual(report['operations']['arm_load'],dict(lower=3*parts,upper=3*parts))
            self.assertEqual(report['invocations'],3*parts)
        for parts in (0,-1,True,1.5):
            with self.assertRaises(ValueError):
                program_work(program,coordinate_repetitions=parts)
        with self.assertRaises(ValueError):
            program_work(program,grid=(9,3),invocations=6,coordinate_domain={'_aks_grid_id_1':3})

    def test_global_preparation_retains_one_copy(self):
        plan=replace(fixture(),domain_axes=(),shared_bytes=320)
        legacy=NS(**vars(plan))
        del legacy.domain_partition
        for shared in (plan,legacy):
            stages=_grid_programs(None,None,None,None,shared,TARGET,'llvm',shared.grid)
            self.assertEqual([s[2] for s in stages],[3,12,27])
            report=grid_work(None,None,None,None,shared,TARGET,'llvm',shared.grid)
            self.assertEqual(report['operations']['arm_load'],dict(lower=3,upper=3))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled native compiler required')
class NativeOwnerWorkTests(unittest.TestCase):
    def test_generated_dispatcher_invocations_match_count_model(self):
        from aks.runtime import Compiler
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'owner-work'
        compiler=Compiler(cache_dir=root)
        for parts in (1,2,3,4):
            plan=fixture()
            if parts>1:plan=partition(plan,0,parts)
            harness=source(plan)+r'''
static uint64_t counts[3];
static int prep0(const void **i,void **o,const int64_t *s,void *w) {++counts[0];return 0;}
static int prep1(const void **i,void **o,const int64_t *s,void *w) {++counts[1];return 0;}
static int compute(const void **i,void **o,const int64_t *s,void *w) {++counts[2];return 0;}
int probe(uint32_t domains) {
  stage stages[3]={0};
  char workspace[1024]={0};
  const void *dummy[1]={workspace};
  pointer offsets[1]={{0,-1}};
  kernel_fn functions[3]={prep0,prep1,compute};
  for(int i=0;i<3;++i) {
    counts[i]=0; stages[i].value.function=functions[i];
    stages[i].value.inputs=dummy; stages[i].inputs=offsets;
  }
  for(uint32_t domain=0;domain<domains;++domain) {
    const void *in[2]={stages,&domain};
    int result=aks_kernel(in,0,0,workspace);
    if(result)return result;
  }
  return 0;
}
uint64_t preparation_count0(void) {return counts[0];}
uint64_t preparation_count1(void) {return counts[1];}
uint64_t computation_count(void) {return counts[2];}
'''
            metadata=dict(abi=2,backend='c',flags=['-std=c11','-O2','-shared','-fPIC'],
                toolchain=compiler.identity,workspace_bytes=1024,
                source_sha256=hashlib.sha256(harness.encode()).hexdigest())
            library,_=compiler._build_artifact(harness,'c',metadata)
            loaded=ctypes.CDLL(str(library))
            loaded.probe.argtypes=[ctypes.c_uint32]
            loaded.probe.restype=ctypes.c_int
            self.assertEqual(loaded.probe(plan.domain_count),0)
            observed=[]
            for name in ('preparation_count0','preparation_count1','computation_count'):
                call=getattr(loaded,name);call.argtypes=[];call.restype=ctypes.c_uint64
                observed.append(call())
            stages=_grid_programs(None,None,None,None,plan,TARGET,'c',plan.grid)
            self.assertEqual(observed,[s[2] for s in stages])


if __name__=='__main__':unittest.main()
