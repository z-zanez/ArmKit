from dataclasses import replace
from types import SimpleNamespace
import unittest

from aks.lowering import Instruction as I, Value as V
from aks.packed_streams import inspect_packed_streams


class PackedStreamTests(unittest.TestCase):

    def test_nested_capture_branch_and_zero_trip(self):
        row,k,base,stride,pos,offset = (V(s,'i64') for s in ('row','k','base','stride','pos','offset'))
        pg=V('pg','vpred'); flag=V('flag','bool')
        read=I('arm_load_i8',V('read','vi8'),(pg,pos))
        loop=I('for',attrs=dict(iv=k,extent=64),body=[
            I('mul',offset,(k,stride)),I('add',pos,(base,offset)),
            I('if',args=(flag,),body=[read])])
        program=SimpleNamespace(setup=[I('constant',stride,attrs={'value':64})],body=[
            I('for',attrs=dict(iv=row,extent=3),body=[I('mul',base,(row,stride)),loop]),
            I('for',attrs=dict(iv=k,extent=0),body=[read])])
        report=inspect_packed_streams(program)
        self.assertEqual(report['status'],'proved')
        self.assertEqual(len(report['reads']),1)
        entry=report['reads'][0]
        self.assertTrue(entry['conditional'])
        self.assertEqual(entry['address'],dict(iterations=64,step_bytes=64,low_byte=0,high_byte=4160))
        self.assertFalse(report['producer_readiness'])
        self.assertEqual(inspect_packed_streams(program,max_nodes=2)['status'],'unknown')

    def test_memory_dependent_extent_and_branch_values_remain_unknown(self):
        k,n,pos=V('k','i64'),V('n','i64'),V('pos','i64')
        read=I('arm_load_i8',V('r','vi8'),(V('p','vpred'),pos))
        for prefix,extent in (([I('load',n,attrs={'input':0})],n),
                              ([I('if_value',pos,args=(V('flag','bool'),))],8)):
            p=SimpleNamespace(setup=[],body=prefix+[I('for',attrs=dict(iv=k,extent=extent),body=[read])])
            self.assertIsNone(inspect_packed_streams(p)['reads'][0]['address'])
        p=SimpleNamespace(setup=[],body=[I('while',body=[read])])
        self.assertEqual(inspect_packed_streams(p)['unsupported_scopes'],['while'])

    def test_real_packed_programs_are_read_only_and_have_proved_streams(self):
        from aks.arm import lower_sme
        from aks.arm_codegen import ArmCEmitter,ArmLLVMEmitter
        from aks.layout import inspect_workspace_layout
        from test_packed_traversal import make_kernel,schedule_for,target
        for dtype in ('i8','f16','bf16'):
            for layout in ('panel-major','tile-interleaved'):
                p=lower_sme(make_kernel(32,64,128,dtype),
                    replace(schedule_for(dtype,4),packed_layout=layout),target())
                before=[e().emit(p) for e in (ArmCEmitter,ArmLLVMEmitter)]
                report=inspect_packed_streams(p)
                self.assertEqual(inspect_workspace_layout(p)['packed_streams'],report)
                proved=[r for r in report['reads'] if r['address'] is not None]
                self.assertTrue(proved,(dtype,layout,report))
                self.assertTrue(any(r['address']['step_bytes']>0 for r in proved))
                self.assertEqual(before,[e().emit(p) for e in (ArmCEmitter,ArmLLVMEmitter)])

    def test_carried_address_is_not_captured_from_its_initial_definition(self):
        k,acc=V('k','i64'),V('acc','i64')
        p=SimpleNamespace(setup=[I('constant',acc,attrs={'value':128})],body=[
            I('reduce',attrs=dict(iv=k,extent=64,acc=acc),body=[
                I('arm_load_i8',V('r','vi8'),(V('pg','vpred'),acc))])])
        self.assertIsNone(inspect_packed_streams(p)['reads'][0]['address'])


if __name__=='__main__': unittest.main()
