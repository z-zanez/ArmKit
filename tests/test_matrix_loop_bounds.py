"""Check packed-loop hints preserve instructions and explicit scheduling."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.lowering import Instruction
from aks.sme_integer import SMEInt8Lowerer
from tests.test_packed_traversal import make_kernel, schedule_for, target


def legacy_loop(self, iv, extent, body, updates):
    return Instruction('for', attrs={'iv': iv, 'extent': extent}, body=body)


class MatrixLoopBoundsTests(unittest.TestCase):
    def compare(self, kernel, schedule, hardware):
        with patch.object(SMEInt8Lowerer, 'packed_reduction_loop', legacy_loop):
            before = lower_sme(kernel, schedule, hardware)
        after = lower_sme(kernel, schedule, hardware)
        changes = []

        def check(old, new):
            self.assertEqual(len(old), len(new))
            for a, b in zip(old, new):
                self.assertEqual(replace(a, body=[], attrs={}), replace(b, body=[], attrs={}))
                if a.attrs != b.attrs:
                    self.assertEqual(a.op, 'for')
                    self.assertEqual(b.attrs, {**a.attrs, 'unroll': False})
                    changes.append(b)
                check(a.body, b.body)
        check(before.setup, after.setup)
        check(before.body, after.body)
        self.assertEqual(before.workspace_bytes, after.workspace_bytes)
        for emitter in (ArmCEmitter, ArmLLVMEmitter):
            source = emitter().emit(after)
            if changes:
                self.assertIn('unroll', source)
        return changes

    def test_types_geometries_tails_and_explicit_unroll(self):
        for bits in (128, 512):
            lanes = bits//32
            for dtype in ('i8', 'f16', 'bf16'):
                for shape in ((lanes, lanes), (lanes, 4*lanes), (2*lanes, 2*lanes)):
                    for unroll in (1, 2, 4):
                        for k in (0, 3, 35):
                            schedule = replace(schedule_for(dtype, lanes=lanes),
                                               tile=(*shape, 32), reduction_unroll=unroll)
                            changes = self.compare(make_kernel(33, 65, k, dtype), schedule, target(bits))
                            if shape == (lanes, lanes) and unroll < 4:
                                self.assertFalse(changes)

    def test_cache_and_existing_pipeline_are_unchanged(self):
        for dtype in ('i8', 'f16', 'bf16'):
            kernel = make_kernel(33, 65, 129, dtype)
            for options in ({'cache_block': (32, 128, 32)},
                            {'k_pipeline': True, 'reduction_unroll': 4, 'load_ahead': 3}):
                self.assertFalse(self.compare(kernel, replace(schedule_for(dtype), **options), target()))


if __name__ == '__main__':
    unittest.main()
