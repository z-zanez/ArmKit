"""Hardware trigonometric selection, streaming boundary and deployment checks."""
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, export_bundle, input_tensor
from aks.arm import lower_sme, lower_sve
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter, VectorCEmitter, VectorLLVMEmitter
from aks.sve_trigonometry import _use_trig_instructions
from test_auto_schedule import TARGET
from test_trigonometry import check_accuracy


def instructions(block):
    for ins in block:
        yield ins
        yield from instructions(ins.body)


class TrigInstructionTests(unittest.TestCase):
    def test_nonstreaming_selection_and_shared_emission(self):
        import llvmlite.binding as llvm
        for bits in (128,256,512,2048):
            for operation in ('sin','cos'):
                x = input_tensor('x',(127,))
                program = lower_sve(Kernel('trig',getattr(x,operation)()),
                    Schedule(matrix_engine='sve',tile=(1,bits//32,1)),
                    Target('aarch64-linux-gnu',features=('sve',),sve_bits=bits))
                ops = list(instructions(program.body))
                stages = [i.attrs['stage'] for i in ops if i.op=='arm_trig_mad']
                self.assertEqual(stages,[4,3,2,1,0])
                c,ir = VectorCEmitter().emit(program),VectorLLVMEmitter().emit(program)
                self.assertIn('svtmad_f32',c)
                self.assertIn('llvm.aarch64.sve.ftmad.x.nxv4f32',ir)
                self.assertIn('MIT License',c+ir)
                llvm.parse_assembly(ir).verify()
        for schedule in (Schedule(matrix_engine='sme'),SimpleNamespace(matrix_engine='sve',streaming_packing=True)):
            self.assertFalse(_use_trig_instructions(SimpleNamespace(schedule=schedule)))

    def test_sme_source_stays_identical(self):
        a,b = input_tensor('a',(17,19)),input_tensor('b',(19,35))
        graph,schedule = Kernel('sme_trig',a.sin()@b),Schedule(matrix_engine='sme')
        for emitter in (ArmCEmitter,ArmLLVMEmitter):
            current = emitter().emit(lower_sme(graph,schedule,TARGET))
            with patch('aks.sve_trigonometry._use_trig_instructions',return_value=False):
                previous = emitter().emit(lower_sme(graph,schedule,TARGET))
            self.assertEqual(current,previous)
            self.assertNotIn('ftmad',current)
            self.assertNotIn('svtmad',current)

    def test_invalid_immediate_rejected(self):
        x = input_tensor('x',(17,))
        program = lower_sve(Kernel('trig',x.sin()),Schedule(matrix_engine='sve',tile=(1,16,1)),TARGET)
        ins = next(i for i in instructions(program.body) if i.op=='arm_trig_mad')
        for value in (-1,8,True,1.5):
            ins.attrs['stage'] = value
            for emitter in (VectorCEmitter,VectorLLVMEmitter):
                with self.assertRaisesRegex(ValueError,'immediate'):
                    emitter().emit(program)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','requires allocated LX2')
class NativeTrigInstructionTests(unittest.TestCase):
    def test_dense_ordinary_ranges_code_and_license(self):
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS',temporary))/'trig-instructions'
            root.mkdir(parents=True,exist_ok=True)
            compiler = Compiler(cache_dir=root/'cache')
            values = np.concatenate((np.linspace(-8192,8192,1_000_003,dtype='f4'),
                np.array([-0.,0.,-1e20,1e20,np.inf,-np.inf,np.nan],dtype='f4')))
            records = []
            for backend in ('llvm','c'):
                for operation in ('sin','cos'):
                    graph = Kernel('trig_dense',getattr(input_tensor('x',values.shape),operation)())
                    current = compiler.build(graph,backend=backend,schedule=Schedule(matrix_engine='sve',tile=(1,32,1)))
                    actual = current(x=values)[0]
                    error = check_accuracy(actual,values,operation)
                    objdump = Path(compiler.identity['compiler']).with_name('llvm-objdump')
                    assembly = subprocess.run([str(objdump),'-d',str(current.library)],check=True,
                                              capture_output=True,text=True).stdout
                    for op in ('ftssel','ftsmul','ftmad'): self.assertRegex(assembly,r'\b'+op+r'\b')
                    self.assertNotIn('smstart',assembly)
                    bundle = export_bundle(current,root/(backend+'-'+operation))
                    self.assertIn('MIT License',(bundle/'licenses/sve-trig.LICENSE').read_text())
                    records.append(dict(backend=backend,operation=operation,samples=values.size,max_ulp=error))
            import json
            (root/'accuracy.json').write_text(json.dumps(records,indent=2)+'\n')
