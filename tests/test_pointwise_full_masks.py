"""Pure pointwise full-mask emission and exact historical stage reconstruction."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import unittest

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter, _pointwise_full_predicates
from aks.preparation_lowering import PreparationStage
from aks.shared_launch import stage_source
from test_auto_schedule import TARGET, offline_compiler
from test_scan import instructions


class PointwiseFullMasksTests(unittest.TestCase):
    def test_widths_tails_immutable_and_idempotent(self):
        for bits in (128,384,512,2048):
            for n in (bits//32,bits//32+1,1024):
                x = input_tensor('x',(n,))
                program = lower_sve(Kernel('full_mask',x*.5),
                    Schedule(matrix_engine='sve',tile=(1,bits//32,1)),replace(TARGET,sve_bits=bits))
                frozen = deepcopy((program.body,program.setup))
                result = _pointwise_full_predicates(program)
                for old,new in zip(instructions(program.body),instructions(result.body)):
                    if old.op != new.op:
                        self.assertEqual(old.op,'arm_predicate')
                        self.assertTrue(old.attrs.get('proven_full'))
                        self.assertEqual(new.op,'arm_full_predicate')
                        self.assertEqual(new.args,())
                    else:
                        self.assertEqual((old.args,old.attrs),(new.args,new.attrs))
                self.assertEqual((program.body,program.setup),frozen)
                self.assertEqual(_pointwise_full_predicates(result),result)
                legacy = VectorCEmitter()
                legacy._legacy_pointwise_masks = True
                self.assertEqual(VectorCEmitter().emit(program),legacy.emit(result))
                self.assertEqual(VectorLLVMEmitter().emit(program),VectorLLVMEmitter().emit(result))
                if n == bits//32:
                    self.assertNotEqual(VectorCEmitter().emit(program),legacy.emit(program))

    def test_unsupported_graphs_modes_and_widths(self):
        x = input_tensor('x',(1024,))
        seed = Schedule(matrix_engine='sve',tile=(1,16,1))
        program = lower_sve(Kernel('plain',x*.5),seed,TARGET)
        for value in (x.sum(),x.exp(),(x,x*.5),x.reshape((32,32))):
            excluded = replace(program,kernel=Kernel('excluded',value))
            self.assertIs(_pointwise_full_predicates(excluded),excluded)
        for altered in (replace(program,sve_bits=None),replace(program,sve_bits=0),
                        replace(program,schedule=replace(seed,math_mode='fast'))):
            self.assertIs(_pointwise_full_predicates(altered),altered)

    def test_shared_stage_legacy_emission_preserves_other_metadata(self):
        compiler = offline_compiler()
        x = input_tensor('x',(1024,))
        kernel = Kernel('shared_pointwise',x*.5)
        schedule = Schedule(matrix_engine='sve',tile=(1,16,1))
        stage = PreparationStage('compute',0,None,lower_sve(kernel,schedule,TARGET))
        # This is an emitter unit fixture, not a shared-preparation admission test.
        stages = SimpleNamespace(producers=(),consumers=(stage,),
                                 plan=SimpleNamespace(to_dict=lambda:{'target':TARGET.to_dict()}))
        changed = 0
        for stage in stages.producers+stages.consumers:
            current,flags,metadata = stage_source(compiler,stage,stages.plan,'c')
            previous,oldflags,oldmeta = stage_source(compiler,stage,stages.plan,'c',legacy_c_pointwise_masks=True)
            self.assertEqual(flags,oldflags)
            self.assertEqual({k:v for k,v in metadata.items() if k != 'source_sha256'},
                             {k:v for k,v in oldmeta.items() if k != 'source_sha256'})
            changed += current != previous
            self.assertEqual(stage_source(compiler,stage,stages.plan,'llvm'),
                             stage_source(compiler,stage,stages.plan,'llvm',legacy_c_pointwise_masks=True))
        self.assertGreater(changed,0)


if __name__ == '__main__':
    unittest.main()
