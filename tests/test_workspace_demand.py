from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sme
from aks.lowering import Instruction, Value
from aks.runtime import Compiler, Executable
from aks.workspace_demand import analyze, conjunction, disjunction, required, validate
from test_auto_schedule import TARGET


class WorkspaceDemandTests(unittest.TestCase):
    def setUp(self):
        self.kernel = Kernel('demand',input_tensor('a',(33,65)) @ input_tensor('x',(65,1)))
        self.program = lower_sme(self.kernel,Schedule(matrix_engine='sme',tile=(16,16,1)),TARGET)

    def test_immutable_computation_and_descriptor_only_demand(self):
        before = repr(self.program)
        plan = analyze(self.program)
        self.assertEqual(repr(self.program),before)
        validate(plan,self.program.workspace_bytes)
        self.assertEqual(required(plan,(65,1,1,1)),0)
        for strides in ((130,2,1,1),(-65,-1,1,1)):
            self.assertEqual(required(plan,strides),self.program.workspace_bytes)
        for strides in ((1,33,1,1),(1,-33,1,1),(-65,1,1,1),(0,1,1,1),(130,1,-1,1)):
            self.assertEqual(required(plan,strides),0)

    def test_metadata_survives_json_without_changing_identity(self):
        plan = analyze(self.program)
        restored = json.loads(json.dumps(plan))
        self.assertEqual(plan,restored)
        for strides in ((65,1,1,1),(1,33,1,1)):
            self.assertEqual(required(plan,strides),required(restored,strides))

    def test_shared_stage_metadata_keeps_legacy_allocation_contract(self):
        compiler = Compiler.__new__(Compiler)
        compiler.identity = dict(triple='aarch64-linux-gnu',version='BiSheng LLVM 17.0.6',
                                 compiler='/unavailable/clang')
        ordinary = compiler._source_metadata(self.program,'llvm',TARGET,'source',kernel=self.kernel)
        stage = compiler._source_metadata(self.program,'llvm',TARGET,'source')
        self.assertIn('workspace_demand',ordinary)
        self.assertNotIn('workspace_demand',stage)
        self.assertEqual({k:v for k,v in ordinary.items() if k != 'workspace_demand'},stage)

    def test_unknown_outputs_do_not_discard_known_input_conditions(self):
        program = lower_sme(self.kernel,Schedule(matrix_engine='sme',tile=(16,16,1),output_layout='strided'),TARGET)
        plan = analyze(program)
        self.assertEqual(required(plan,(65,1,1,1,None,None)),0)
        self.assertEqual(required(plan,(1,33,1,1,None,None)),0)
        self.assertEqual(required(plan,(130,2,1,1,None,None)),program.workspace_bytes)

    def test_missing_guard_value_and_integer_overflow_retain_storage(self):
        plan = dict(version=1,maximum=256,stride_count=1,
                    regions=[(256,('gt','bool',('mul','i64',('stride',0),('int',2)),('int',0)))])
        validate(plan,256)
        self.assertEqual(required(plan,(-1,)),0)
        self.assertEqual(required(plan,(None,)),256)
        self.assertEqual(required(plan,((1<<63)-1,)),256)

    def test_boolean_comparisons_and_absorption(self):
        parent = ('eq','bool',('stride',0),('int',1))
        child = conjunction(parent,('eq','bool',('stride',1),('int',1)))
        self.assertEqual(disjunction(child,parent),parent)
        self.assertEqual(disjunction(parent,child),parent)
        plan = dict(version=1,maximum=64,stride_count=1,
                    regions=[(64,('eq','bool',parent,('bool',False)))])
        validate(plan,64)
        self.assertEqual(required(plan,(1,)),0)
        self.assertEqual(required(plan,(2,)),64)

    def test_retains_actual_offsets_for_partial_and_overlapping_regions(self):
        plan = dict(version=1,maximum=1024,stride_count=1,regions=[
            (128,('bool',True)),(1024,('ne','bool',('stride',0),('int',1)))])
        validate(plan,1024)
        self.assertEqual(required(plan,(1,)),128)
        self.assertEqual(required(plan,(2,)),1024)
        self.assertEqual(required(plan,(None,)),1024)

    def test_unconditional_or_unknown_control_keeps_maximum(self):
        base,unknown = Value('base','i64'),Value('unknown','bool')
        load = Instruction('workspace_load',Value('value','f32'),(base,))
        program = SimpleNamespace(workspace_bytes=256,region_plan=None,allocations=((0,256,True),),
            workspace_references=(('base',0,4,0),),setup=[Instruction('constant',base,attrs={'value':0})],
            body=[load],stride_count=1)
        self.assertIsNone(analyze(program))
        program.body = [Instruction('if',args=(unknown,),body=[load])]
        self.assertIsNone(analyze(program))
        program.workspace_references = ()
        self.assertIsNone(analyze(program))

    def test_opaque_or_missing_allocation_keeps_legacy_contract(self):
        self.program.region_plan = [{'opaque':True}]
        self.assertIsNone(analyze(self.program))
        self.program.region_plan = None
        self.program.allocations = ()
        self.assertIsNone(analyze(self.program))

    def test_selected_packed_addresses_and_unknown_guards(self):
        stride,one,selected,base,pg,direct,coordinate = [Value(n,t) for n,t in
            [('stride','i64'),('one','i64'),('selected','bool'),('base','i64'),
             ('pg','vpred'),('direct','i64'),('coordinate','i64')]]
        setup = [Instruction('stride',stride,attrs={'slot':0}),
            Instruction('constant',one,attrs={'value':1}),
            Instruction('eq',selected,(stride,one)),
            Instruction('constant',base,attrs={'value':0}),
            Instruction('constant',direct,attrs={'value':0}),
            Instruction('constant',coordinate,attrs={'value':0})]
        for op,args in [('arm_packed_load',(pg,base,direct,selected)),
                        ('arm_packed_load',(pg,base,direct,selected,coordinate)),
                        ('arm_stream_prefetch',(base,direct,selected,coordinate))]:
            with self.subTest(op=op,args=len(args)):
                ins = Instruction(op,args=args)
                program = SimpleNamespace(workspace_bytes=256,region_plan=None,
                    allocations=((0,256,True),),workspace_references=(('base',0,4,0),),
                    setup=setup,body=[ins],stride_count=1)
                plan = analyze(program)
                self.assertEqual(required(plan,(1,)),0)
                self.assertEqual(required(plan,(2,)),256)
                self.assertEqual(required(plan,(None,)),256)
                program.body += [Instruction('workspace_load',args=(base,))]
                self.assertIsNone(analyze(program))
                program.body = [ins]
                program.setup = setup[:2] + setup[3:]
                self.assertIsNone(analyze(program))
                program.setup = setup
                program.body = [Instruction(op,args=(*args[:-1],base))]
                self.assertIsNone(analyze(program))

    def test_rejects_invalid_or_unbounded_metadata(self):
        plan = analyze(self.program)
        for field,value in [('maximum',0),('version',True),('stride_count',True),('regions',[])]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                validate(dict(plan,**{field:value}),self.program.workspace_bytes)
        for expression in [('bool',1),('stride',999),('int',1<<64)]:
            with self.assertRaises(ValueError):
                validate(dict(plan,regions=[(1,expression)]),self.program.workspace_bytes)
        expression = ('bool',True)
        for _ in range(26): expression = ('not',expression)
        with self.assertRaises(ValueError):
            validate(dict(plan,regions=[(1,expression)]),self.program.workspace_bytes)
        for strides in ((1,),(65,True,1,1),(65,1<<64,1,1)):
            with self.assertRaises(ValueError): required(plan,strides)

    def test_legacy_executable_without_demand_uses_advertised_maximum(self):
        executable = object.__new__(Executable)
        executable._resolver = None
        executable.workspace_bytes = 256
        self.assertEqual(executable._workspace_requirement((),()),256)

    def test_validated_buffers_support_output_iterators(self):
        executable = object.__new__(Executable)
        executable._resolver = None
        executable.workspace_bytes = self.program.workspace_bytes
        executable.kernel = self.kernel
        executable.metadata = {'metadata':{'abi':2}}
        executable._allocation_demand = deepcopy(analyze(self.program))
        executable._check_target = lambda: None
        a,x = np.ones((33,65),'f4'),np.ones((65,1),'f4')
        output = np.empty((33,1),'f4')
        arrays,outputs,workspace = executable._prepare_buffers({'a':a,'x':x},iter((output,)),None)
        self.assertEqual(workspace.nbytes,0)
        self.assertIs(outputs[0],output)
        _,_,direct_workspace = executable._prepare_buffers(
            {'a':np.asfortranarray(a),'x':x},(output,),workspace)
        self.assertEqual(direct_workspace.nbytes,0)
        padded = np.ones((33,130),'f4')[:,::2]
        with self.assertRaises(ValueError):
            executable._prepare_buffers({'a':padded,'x':x},(output,),workspace)


if __name__ == '__main__': unittest.main()
