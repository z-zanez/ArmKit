from dataclasses import replace
import os
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.preparation import validate_preparations
from aks.sme_outline import stream_regions
from tests import test_fp32_grid as grids


class FP32ZAPackTests(unittest.TestCase):
    def test_workspace_layout_and_streaming_regions(self):
        for bits in (128, 512, 2048):
            lanes = bits // 32
            for shape in ((lanes + 1, lanes * 2 + 3, lanes + 1), (1,1,1), (17,19,0), (0,19,13)):
                kernel = grids.make_kernel(shape, True)
                for packed in (False, True):
                    schedule = Schedule(matrix_engine='sme', tile=(2 * lanes, 2 * lanes, 7), pack_rhs=packed)
                    old = lower_sme(kernel, schedule, grids.target(bits))
                    new = lower_sme(kernel, replace(schedule, za_pack=True), grids.target(bits))
                    self.assertEqual(new.workspace_bytes, old.workspace_bytes)
                    self.assertEqual(new.allocations, old.allocations)
                    self.assertEqual([r.layout for r in new.preparations], [r.layout for r in old.preparations])
                    self.assertEqual(new.body, old.body)
                    validate_preparations(new)
                    for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(new)
                    if min(shape) > 1:
                        self.assertTrue(stream_regions(new))

    def test_shared_preparation_emitters(self):
        from aks.shared_launch import lower_shared
        from aks.preparation_lowering import emit_preparation_stage
        kernel = grids.make_kernel((65,67,17))
        schedule = Schedule(matrix_engine='sme', tile=(32,32,7), za_pack=True,
            pack_rhs=True, threads=2, shared_packing=True, task_shape=(48,48))
        stages = lower_shared(kernel, schedule, grids.target())
        self.assertTrue(any(stream_regions(s.program) for s in stages.producers))
        for stage in stages.producers + stages.consumers:
            for backend in ('llvm','c'): emit_preparation_stage(stage, backend)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME machine')
class NativeFP32ZAPackTests(grids.NativeFP32GridTests):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from aks.runtime import Compiler
        cls.root = cls.root / 'za-pack'
        cls.compiler = Compiler(cache_dir=cls.root / 'kernels')

    def setUp(self):
        self.control_build = self.compiler.build
        def build(*args, **kwargs):
            schedule = kwargs.get('schedule')
            if schedule is not None: kwargs['schedule'] = replace(schedule, za_pack=True)
            return self.control_build(*args, **kwargs)
        redirect = patch.object(self.compiler, 'build', side_effect=build)
        redirect.start()
        self.addCleanup(redirect.stop)

    def test_bitwise_packing_views_strides_and_repeated_calls(self):
        rng = np.random.default_rng(42171)
        a = rng.integers(0, 2**32, (66,17), dtype='u4').view('f4')
        b = rng.integers(0, 2**32, (17,70), dtype='u4').view('f4')
        ai, bi = input_tensor('a', a.shape), input_tensor('b', b.shape)
        kernel = Kernel('fp32_za_views', ai[::2,:] @ bi[:,::2])
        inputs = [dict(a=a.copy(), b=b.copy(order='F')),
                  dict(a=a.copy(order='F'), b=b.copy()),
                  dict(a=a.copy()[::-1,:], b=b.copy(order='F')[:,::-1]),
                  dict(a=a.copy()[:,::-1], b=b.copy(order='F')[::-1,:])]
        for backend in ('llvm','c'):
            for packed in (False, True):
                schedule = Schedule(matrix_engine='sme', tile=(2*self.lanes,2*self.lanes,7), pack_rhs=packed)
                control = self.control_build(kernel, backend=backend, schedule=schedule)
                candidate = self.compiler.build(kernel, backend=backend, schedule=schedule)
                self.assertEqual(control.workspace_bytes, candidate.workspace_bytes)
                for values in inputs:
                    for mutation in (0, 1):
                        values['a'].view('u4')[0,0] ^= np.uint32(mutation)
                        buffers = [np.full(control.workspace_bytes + 128, 165, 'u1') for _ in range(2)]
                        outputs = []
                        before = {name: value.tobytes() for name, value in values.items()}
                        for exe, work in zip((control,candidate), buffers):
                            outputs.append(exe(**values, workspace=work[64:-64])[0].copy())
                            np.testing.assert_array_equal(work[:64], 165)
                            np.testing.assert_array_equal(work[-64:], 165)
                        np.testing.assert_array_equal(buffers[0], buffers[1])
                        np.testing.assert_array_equal(outputs[0].view('u4'), outputs[1].view('u4'))
                        self.assertEqual(before, {name: value.tobytes() for name, value in values.items()})


if __name__ == '__main__': unittest.main()
