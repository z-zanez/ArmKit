from dataclasses import replace
import unittest

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.lowering import Instruction, Value
from aks.preparation import validate_preparations, _compact_private_allocations
from aks.preparation_demand import _fold, unused_preparations, specialize_unused_preparations
from aks.preparation_lowering import _relocate
from test_auto_schedule import TARGET
from test_sme_column_epilogue import expression


def case(kind='residual', column_input=True, column_output=True):
    kernel = expression(kind=kind)
    program = lower_sme(kernel, Schedule(matrix_engine='sme', output_layout='strided'), TARGET)
    arrays = tuple(np.ones(n.shape, 'f4', order='F' if column_input else 'C') for n in kernel.inputs)
    outputs = tuple(np.empty(n.shape, 'f4', order='F' if column_output else 'C') for n in kernel.outputs)
    return program, arrays, outputs


class PreparationDemandTests(unittest.TestCase):
    def test_only_unreachable_epilogue_pack_is_removed(self):
        program, arrays, outputs = case()
        before = repr(program)
        indices, guards = unused_preparations(program, arrays, outputs)
        self.assertTrue(indices)
        self.assertEqual([program.preparations[i].operand.attr('name') for i in indices], ['residual'])
        changed, ordinals = specialize_unused_preparations(program, indices, guards)
        self.assertEqual(len(ordinals), len(program.preparations)-1)
        validate_preparations(changed)
        mapping, size = _compact_private_allocations(changed.allocations, 0)
        for base, extent, _ in changed.allocations:
            if not extent: mapping.setdefault(base, 0)
        changed = _relocate(changed, mapping, size)
        self.assertLess(changed.workspace_bytes, program.workspace_bytes)
        for emitter in (ArmCEmitter, ArmLLVMEmitter): self.assertTrue(emitter().emit(changed))
        self.assertEqual(repr(program), before)

    def test_horizontal_or_incompatible_input_keeps_pack(self):
        for input_layout, output_layout in ((False, False), (False, True), (True, False)):
            program, arrays, outputs = case(column_input=input_layout, column_output=output_layout)
            self.assertEqual(unused_preparations(program, arrays, outputs), ((), ()))

    def test_pipeline_layout_folding_drops_only_deleted_reference_definitions(self):
        for options in ({'reduction_unroll': 4}, {'k_pipeline': True, 'reduction_unroll': 4}):
            kernel = expression(kind='residual')
            program = lower_sme(kernel, Schedule(matrix_engine='sme', tile=(32,32,7),
                output_layout='strided', **options), TARGET)
            arrays = tuple(np.ones(n.shape,'f4',order='F' if n.attr('name') == 'residual' else 'C')
                           for n in kernel.inputs)
            outputs = (np.empty(kernel.outputs[0].shape,'f4',order='F'),)
            indices, guards = unused_preparations(program, arrays, outputs)
            changed, _ = specialize_unused_preparations(program, indices, guards)
            self.assertTrue(changed.allocations)
            mapping, size = _compact_private_allocations(changed.allocations, 0)
            relocated = _relocate(changed, mapping, size)
            for emitter in (ArmCEmitter, ArmLLVMEmitter): self.assertTrue(emitter().emit(relocated))
            missing = replace(program, workspace_references=program.workspace_references+
                              (('undeclared',changed.allocations[0][0],1,0),))
            corrupted, _ = specialize_unused_preparations(missing, indices, guards)
            with self.assertRaisesRegex(ValueError, 'no constant definition'):
                _relocate(corrupted,mapping,size)

    def test_shared_operand_is_not_dead(self):
        a,b = input_tensor('a',(17,17)),input_tensor('b',(17,17))
        kernel = Kernel('shared_operand', a @ b + b)
        program = lower_sme(kernel, Schedule(matrix_engine='sme',output_layout='strided'), TARGET)
        arrays = tuple(np.ones(n.shape,'f4',order='F') for n in kernel.inputs)
        self.assertEqual(unused_preparations(program,arrays,(np.empty((17,17),'f4',order='F'),)),((),()))

    def test_unknown_guards_and_live_addresses_are_not_removed(self):
        program, arrays, outputs = case()
        indices, guards = unused_preparations(program,arrays,outputs)
        with self.assertRaisesRegex(ValueError,'guards'):
            specialize_unused_preparations(program,indices,guards+(('missing',True),))
        with self.assertRaisesRegex(ValueError,'reachable'):
            specialize_unused_preparations(program,(0,),guards)
        region = program.preparations[indices[0]]
        address = Value(next(r[0] for r in program.workspace_references if r[1]==region.buffer),'i64')
        for extra in (Instruction('opaque',args=(address,)),
                      Instruction('opaque',attrs={'nested':[address]}),
                      Instruction('opaque',attrs={'workspace':region.buffer})):
            self.assertEqual(unused_preparations(replace(program,body=program.body+[extra]),arrays,outputs),((),()))

    def test_fold_only_total_metadata_and_does_not_capture_setup(self):
        a,b,c=Value('a','i64'),Value('b','i64'),Value('c','bool')
        body=[Instruction('constant',result=a,attrs={'value':1,'_workspace_base':0}),
              Instruction('constant',result=b,attrs={'value':1}),
              Instruction('eq',result=c,args=(a,b)),Instruction('if',args=(c,),body=[Instruction('effect')])]
        self.assertEqual(_fold(body,strides=())[1],())
        body[0]=Instruction('stride',result=a,attrs={'slot':0})
        folded,guards=_fold(body,strides=(1,))
        self.assertEqual(guards,(('c',True),))
        self.assertEqual(folded[-1].op,'effect')
        self.assertEqual(_fold(body,strides=(2,))[1],(('c',False),))
        body[0]=Instruction('load',result=a,attrs={'input':0})
        self.assertEqual(_fold(body,strides=(1,))[1],())

    def test_bad_indices_guards_and_overlap_rejected(self):
        program,arrays,outputs=case()
        indices,guards=unused_preparations(program,arrays,outputs)
        for invalid in ((True,),(-1,),(999,),(indices[0],indices[0])):
            with self.assertRaises(ValueError): specialize_unused_preparations(program,invalid,guards)
        for invalid in ((('x',1),),guards+guards,[] ):
            with self.assertRaises(ValueError): specialize_unused_preparations(program,indices,invalid)
        region=program.preparations[indices[0]]
        with self.assertRaisesRegex(ValueError,'overlaps'):
            specialize_unused_preparations(replace(program,allocations=program.allocations+
                ((region.buffer+1,8,False),)),indices,guards)


if __name__ == '__main__': unittest.main()
