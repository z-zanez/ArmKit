from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Schedule
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.preparation import validate_preparations
from tests.test_packed_traversal import make_kernel, schedule_for
from tests.test_packed_unroll import matrix_trace
from tests.test_tile_group import target


def panel_order(panels, groups, width):
    return [(p, g) for start in range(0, panels, width) for g in range(groups)
            for p in range(start, min(start + width, panels))]


class PackedLayoutTests(unittest.TestCase):
    def test_schedule_tuning_and_rejections(self):
        from aks import packed_gemm_candidates, schedule_candidates
        self.assertNotIn('packed_layout', Schedule().to_dict())
        schedule = Schedule(matrix_engine='sme', packed_layout='tile-interleaved', threads=2)
        self.assertEqual(Schedule(**schedule.to_dict()), schedule)
        self.assertEqual(schedule.child_schedule().packed_layout, 'tile-interleaved')
        for invalid in (None, False, '', 'interleaved'):
            with self.assertRaises(ValueError): Schedule(matrix_engine='sme', packed_layout=invalid)
        for engine in ('scalar', 'sve'):
            with self.assertRaises(ValueError): Schedule(matrix_engine=engine, packed_layout='tile-interleaved')
        with self.assertRaisesRegex(NotImplementedError, 'INT8, FP16 or BF16'):
            lower_sme(make_kernel(17, 33, 35, 'f32'), schedule.child_schedule(), target())
        base = packed_gemm_candidates(target(), 'bf16', bf16_mode='sme-standard', za_tiles=(4,))
        choices = schedule_candidates(base, axes={'packed_layout': ('panel-major', 'tile-interleaved')})
        self.assertEqual([c.schedule.packed_layout for c in choices], ['panel-major', 'tile-interleaved'])

    def test_order_workspace_and_preparation_identity(self):
        for bits in (128, 512, 2048):
            lanes = bits // 32
            for dtype, grouped, paired in (('i8', False, False), ('f16', False, False),
                    ('bf16', False, False), ('i8', True, False), ('i8', True, True)):
                kernel = make_kernel(lanes * 2 + 1, lanes * 4 + 1, 35, dtype, grouped)
                grids = ((1, 2),) if grouped else ((1, 4), (2, 2), (4, 1))
                for mr, nr in grids:
                    base = replace(schedule_for(dtype, mr * nr, lanes, paired),
                        tile=(mr * lanes, nr * lanes, 32), tile_order='column-major', tile_group=(2, 3),
                        **({} if grouped else dict(reduction_unroll=2, load_ahead=1)))
                    old = lower_sme(kernel, base, target(bits))
                    new = lower_sme(kernel, replace(base, packed_layout='tile-interleaved'), target(bits))
                    self.assertEqual(new.workspace_bytes, old.workspace_bytes)
                    validate_preparations(new)
                    inverse = {}
                    for region in new.preparations[:2]:
                        layout = dict(region.layout)
                        panels = (region.operand.shape[layout['axis']] + lanes - 1) // lanes
                        groups, width = layout['groups'], layout['tile_panels']
                        for position, (p, g) in enumerate(panel_order(panels, groups, width)):
                            inverse[region.buffer + position * lanes * 4] = region.buffer + (p * groups + g) * lanes * 4
                    actual = [('zero',) if len(event) == 1 else (event[0], inverse[event[1]], inverse[event[2]])
                              for event in matrix_trace(new)]
                    self.assertEqual(actual, matrix_trace(old))
                    self.assertNotEqual(old.preparations[1].layout, new.preparations[1].layout)
                    for emitter in (ArmCEmitter, ArmLLVMEmitter): self.assertNotIn('cblas', emitter().emit(new))

    def test_empty_and_single_tile(self):
        for dtype in ('i8', 'f16', 'bf16'):
            for shape in ((0, 7, 3), (7, 0, 3), (7, 9, 0), (1, 1, 1)):
                kernel = make_kernel(*shape, dtype)
                base = schedule_for(dtype, 1)
                old = lower_sme(kernel, base, target())
                new = lower_sme(kernel, replace(base, packed_layout='tile-interleaved'), target())
                self.assertEqual(old.workspace_bytes, new.workspace_bytes)
                for emitter in (ArmCEmitter, ArmLLVMEmitter):
                    self.assertEqual(emitter().emit(old), emitter().emit(new))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1' and importlib.util.find_spec('ml_dtypes'),
                     'requires scheduled SME and BF16 provider')
class PackedLayoutNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks import Target
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'packed-layout'
        cls.compiler = Compiler(cache_dir=cls.root)
        cls.lanes = Target.host().sme_bits // 32

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def check(self, dtype, shape, grid, *, raw=False, grouped=False, paired=False):
        from aks import bfloat16_dtype
        from tests.test_bfloat16_sme import reference
        from tests.test_packed_traversal import PackedTraversalNativeTests
        rng = np.random.default_rng(9512)
        values = PackedTraversalNativeTests.inputs(self, shape, dtype, grouped, not raw)
        if raw:
            values = {name: rng.integers(0, 65536, v.shape, dtype='u2').view(bfloat16_dtype())
                      for name, v in values.items()}
        kernel = make_kernel(*shape, dtype, grouped, not raw)
        schedule = replace(schedule_for(dtype, grid[0] * grid[1], self.lanes, paired),
            tile=(grid[0] * self.lanes, grid[1] * self.lanes, 32), packed_layout='tile-interleaved')
        program = lower_sme(kernel, schedule, target(self.lanes * 32))
        for strided in (False, True):
            inputs = {name: (v.T.copy().T[:, ::-1] if strided and v.ndim == 2 else v) for name, v in values.items()}
            expected = reference(inputs['a'], inputs['b']) if raw else kernel.interpret(**inputs)[0]
            expected_bytes = np.full(program.workspace_bytes, 165, 'u1')
            packed_regions = [r for r in program.preparations if dict(r.layout).get('kind') == 'sme-words']
            for region in packed_regions:
                layout = dict(region.layout)
                axis = layout['axis']
                operand = inputs['a'] if axis == 0 else inputs['b'].T
                extent, k = operand.shape
                width, groups = layout['tile_panels'], layout['groups']
                packed = np.ndarray(((extent + self.lanes - 1) // self.lanes * groups,
                    self.lanes, 4), 'u1', buffer=expected_bytes, offset=region.buffer)
                packed.fill(0)
                lookup = {pg: i for i, pg in enumerate(panel_order((extent + self.lanes - 1) // self.lanes, groups, width))}
                size = operand.itemsize
                raw_bytes = np.ascontiguousarray(operand).view('u1').reshape(extent, k, size)
                for outer in range(extent):
                    for q in range(k):
                        if grouped:
                            group = q // 7 * layout['groups_per_scale'] + q % 7 // 4
                            byte = q % 7 % 4
                        else:
                            group, byte = q // layout['group_width'], q % layout['group_width']
                        position = lookup[outer // self.lanes, group]
                        packed[position, outer % self.lanes, byte * size:(byte + 1) * size] = raw_bytes[outer, q]
            for backend in ('llvm', 'c'):
                exe = self.compiler.build(kernel, backend=backend, schedule=schedule)
                work = np.full(exe.workspace_bytes + 128, 165, 'u1')
                owner = np.full(shape[0] * shape[1] + 32, 12345, 'f4')
                output = owner[16:-16].reshape(shape[:2])
                original = {name: v.tobytes() for name, v in inputs.items()}
                exe(**inputs, outputs=(output,), workspace=work[64:-64])
                np.testing.assert_array_equal(output.view('u4'), expected.view('u4'))
                for region in packed_regions:
                    start, end = region.buffer, region.buffer + region.size
                    np.testing.assert_array_equal(work[64 + start:64 + end], expected_bytes[start:end])
                np.testing.assert_array_equal(work[:64], 165)
                np.testing.assert_array_equal(work[-64:], 165)
                np.testing.assert_array_equal(owner[:16], 12345)
                np.testing.assert_array_equal(owner[-16:], 12345)
                self.assertEqual(original, {name: v.tobytes() for name, v in inputs.items()})

    def test_types_grids_tails_and_packing(self):
        for dtype in ('i8', 'f16', 'bf16'):
            for grid in ((1, 4), (2, 2), (4, 1)):
                self.check(dtype, (self.lanes * 2 + 1, self.lanes * 4 + 1, 35), grid)
        for paired in (False, True):
            self.check('i8', (19, 37, 15), (1, 2), grouped=True, paired=paired)

    def test_empty_and_bfloat_encodings(self):
        for shape in ((0, 9, 3), (9, 0, 3), (5, 7, 0), (1, 1, 1)):
            self.check('i8', shape, (1, 4))
        self.check('bf16', (17, 65, 35), (2, 2), raw=True)


if __name__ == '__main__': unittest.main()
