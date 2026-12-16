"""Architectural FP32-to-i32 saturation matches the existing all-lane contract."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import ArmLLVMEmitter, VectorLLVMEmitter


def generic_conversion(emitter, value):
    return emitter.intrinsic('llvm.fptosi.sat.nxv4i32.nxv4f32',
                             emitter.vi, [emitter.vf], [value])


def corpus():
    rng = np.random.default_rng(260111)
    values = rng.integers(0,2**32,300003,dtype='u4').view('f4')
    boundaries = np.array([-2**31,2**31,-128,127,0,255,-2.5,-1.5,-.5,.5,1.5,2.5],dtype='f4')
    special = np.array([0,0x80000000,1,0x80000001,0x007fffff,0x807fffff,
                        0x7f800000,0xff800000,0x7fc12345,0x7f812345,0xffc12345,0xff812345],dtype='u4').view('f4')
    return np.concatenate((values,boundaries,np.nextafter(boundaries,np.float32(-np.inf)),
                           np.nextafter(boundaries,np.float32(np.inf)),special))


class SaturatingInstructionTests(unittest.TestCase):
    def test_intrinsic_and_all_lane_semantics(self):
        import llvmlite.binding as llvm
        emitter = ArmLLVMEmitter()
        emitter.counter,emitter.lines,emitter.declarations,emitter.values = 0,[],set(),{}
        expression = emitter.saturating_vector_i32('%x')
        self.assertIn('fcvtzs.nxv4i32.nxv4f32',expression)
        self.assertTrue(any('i32 31' in line for line in emitter.lines))
        for bits in (128,256,512,2048):
            x = input_tensor('x',(17,))
            graph = Kernel('saturate',x.cast('i32',rounding='nearest_even',saturate=True))
            program = lower_sve(graph,Schedule(matrix_engine='sve',tile=(1,bits//32,1)),
                                Target('aarch64-linux-gnu',features=('sve',),sve_bits=bits))
            ir = VectorLLVMEmitter().emit(program)
            self.assertNotIn('llvm.fptosi.sat',ir)
            llvm.parse_assembly(ir).verify()


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1','requires allocated LX2')
class NativeSaturatingInstructionTests(unittest.TestCase):
    def test_random_bits_and_all_policies_match_previous(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS',temporary))/'saturating-instruction'
            root.mkdir(parents=True,exist_ok=True)
            compiler = Compiler(cache_dir=root/'cache')
            values = corpus()[::-1]
            frozen = values.copy()
            x = input_tensor('x',values.shape)
            graph = Kernel('saturating_corpus',tuple(x.cast(dtype,rounding=mode,saturate=True)
                for dtype in ('i32','i8','u8') for mode in ('nearest_even','trunc','floor','ceil')))
            schedule = Schedule(matrix_engine='sve',tile=(1,32,1))
            with np.errstate(all='ignore'): expected = graph.interpret(x=values)
            with patch.object(ArmLLVMEmitter,'saturating_vector_i32',generic_conversion):
                previous = compiler.build(graph,backend='llvm',schedule=schedule)
            current = compiler.build(graph,backend='llvm',schedule=schedule)
            native_c = compiler.build(graph,backend='c',schedule=schedule)
            for executable in (previous,current,native_c):
                guards = [guarded_empty(y.shape,y.dtype) for y in expected]
                actual = executable(x=values,outputs=tuple(g.array for g in guards))
                for out,ref,guard in zip(actual,expected,guards):
                    np.testing.assert_array_equal(out,ref)
                    guard.check()
                np.testing.assert_array_equal(values.view('u4'),frozen.view('u4'))
            objdump = Path(compiler.identity['compiler']).with_name('llvm-objdump')
            assembly = subprocess.run([str(objdump),'-d',str(current.library)],check=True,
                                      capture_output=True,text=True).stdout
            self.assertIn('fcvtzs',assembly)
            self.assertNotIn('fcmuo',assembly)
            (root/'accuracy.json').write_text(json.dumps(dict(samples=values.size,policies=12,
                implementations=3,exact=True,input_unchanged=True,guards=True),indent=2)+'\n')
