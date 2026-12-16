from dataclasses import dataclass, replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, gather, input_tensor
from aks.arm_codegen import _gather_inactive_values
from aks.lowering import Instruction, Value


@dataclass
class Fixture:
    setup: list
    body: list


class GatherMaskTests(unittest.TestCase):
    def test_positive_zero_proof_and_conversion_boundaries(self):
        for storage in ('f32', 'i32', 'f16', 'bf16'):
            for number in (0., -0., 3.):
                scalar, fallback = Value('zero', 'f32'), Value('fallback', 'vf32')
                program = Fixture([], [
                    Instruction('constant', scalar, attrs={'value': number}),
                    Instruction('arm_splat', fallback, (scalar,)),
                    Instruction('arm_gather', Value('read', 'vf32'),
                                (Value('pg','vpred'), Value('index','vi32'), fallback, Value('stride','i64')),
                                {'storage': storage, 'input': 0})])
                result = _gather_inactive_values(program).body[-1]
                supported = storage in {'f32', 'i32'}
                self.assertEqual(bool(result.attrs.get('hardware_masked_index')), supported)
                positive_zero = number == 0 and not np.signbit(number)
                self.assertEqual(bool(result.attrs.get('zero_fallback')), supported and positive_zero)
                self.assertNotIn('zero_fallback', program.body[-1].attrs)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativeGatherMaskTests(unittest.TestCase):
    def build_pair(self, kernel, backend, directory):
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=directory)
        schedule = replace(Schedule(**compiler.plan(kernel, backend=backend)['schedule']), output_layout='strided')
        with patch('aks.arm_codegen._gather_inactive_values', side_effect=lambda p: p):
            old = Compiler(cache_dir=directory).build(kernel, backend=backend, schedule=schedule)
        new = compiler.build(kernel, backend=backend, schedule=schedule)
        return old, new

    def test_inactive_indices_fallback_bits_and_strides(self):
        from aks.testing import guarded_empty
        directory = Path(os.environ['AKS_TEST_ARTIFACTS'])/'gather-masks'
        for dtype, fallbacks in (('f32', (0., -0., 3.25)), ('i32', (0, -7))):
            storage = 'f4' if dtype == 'f32' else 'i4'
            for fallback in fallbacks:
                x, index, mask = input_tensor('x',(37,),dtype), input_tensor('index',(33,),'i32'), input_tensor('mask',(33,),'i32')
                kernel = Kernel('gather_masks', gather(x,index,mask=mask > 0,other=fallback))
                for backend in ('c','llvm'):
                    pair = self.build_pair(kernel,backend,directory)
                    output = guarded_empty((66,),storage)
                    output.array.fill(-731)
                    scratch = guarded_empty((max(e.workspace_bytes for e in pair),),'u1')
                    raw = np.arange(74,dtype=storage)
                    if dtype == 'f32': raw[:5] = [np.nan, np.inf, -np.inf, -0., 0.]
                    index_data = np.resize(np.array([0,36,17,2**31-1,-2**31,-1,37],'i4'),33)
                    mask_data = np.zeros(33,'i4')
                    before = raw.copy()
                    for stride in (-2,-1,1,2):
                        data = raw[::stride][:37]
                        calls = [e.prepare(x=data,index=index_data,mask=mask_data,
                                 outputs=(output.array[::2],),workspace=scratch.array) for e in pair]
                        for mode in (0,1,2):
                            mask_data[:] = np.resize([0,1],33) if mode == 2 else mode
                            wanted = np.full(33,fallback,dtype=storage)
                            active = (mask_data > 0) & (index_data >= 0) & (index_data < 37)
                            wanted[active] = data[index_data[active]]
                            for call in calls:
                                for _ in range(2):
                                    np.testing.assert_array_equal(call()[0].view('u4'),wanted.view('u4'))
                                    np.testing.assert_array_equal(output.array[1::2],-731)
                                    np.testing.assert_array_equal(raw.view('u4'),before.view('u4'))
                                    output.check(); scratch.check()

    def test_wide_strides_keep_inactive_pointer_offsets_safe(self):
        from aks.testing import guarded_empty
        directory = Path(os.environ['AKS_TEST_ARTIFACTS'])/'wide-gather'
        x, index, mask = input_tensor('x',(2,)), input_tensor('index',(33,),'i32'), input_tensor('mask',(33,),'i32')
        kernel = Kernel('wide_masked_gather',gather(x,index,mask=mask > 0,other=-0.))
        raw = np.array([17.], 'f4')
        data = np.lib.stride_tricks.as_strided(raw,shape=(2,),strides=(2**34,),writeable=False)
        indices = np.full(33, 1,'i4'); indices[0] = 0
        masks = np.zeros(33,'i4'); masks[0] = 1
        expected = np.full(33,-0.,'f4'); expected[0] = 17.
        for backend in ('c','llvm'):
            for exe in self.build_pair(kernel,backend,directory):
                # Index and mask inputs may reserve ordinary packing scratch;
                # the large-stride source itself is read only under its mask.
                output = guarded_empty((66,),'f4')
                output.array.fill(-731)
                scratch = guarded_empty((exe.workspace_bytes,),'u1')
                call = exe.prepare(x=data,index=indices,mask=masks,
                    outputs=(output.array[::2],),workspace=scratch.array)
                for active in (True,False,True):
                    masks[0] = int(active)
                    expected[0] = 17. if active else -0.
                    np.testing.assert_array_equal(call()[0].view('u4'),expected.view('u4'))
                    np.testing.assert_array_equal(output.array[1::2],-731)
                    output.check(); scratch.check()
        self.assertEqual(raw[0],17.)
