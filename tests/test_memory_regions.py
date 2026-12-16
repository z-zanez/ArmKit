from dataclasses import replace
from types import SimpleNamespace
import unittest

from aks import Kernel, Schedule, input_tensor
from aks.lowering import Instruction, LoopProgram, Value
from aks.memory_regions import ByteRange, integer_range
from aks.pipeline_dependencies import effects, operand_stage, validate_reordering
from aks.preparation import validate_preparations
from aks.workspace import plan_workspace
import test_preparation as preparation_tests


def access(name, offset, op='workspace_load', dtype='f32', **attrs):
    address, value = Value(name + '_address', 'i64'), Value(name, dtype)
    pg = Value('predicate', 'bool')
    constant = Instruction('constant', result=address, attrs={'value': offset})
    if op.startswith('arm_'):
        args = (pg, address, value) if 'store' in op else (pg, address)
    else:
        args = (address, value) if 'store' in op else (address,)
    return [constant, Instruction(op, result=None if 'store' in op else value,
                                  args=args, attrs=attrs)]


class MemoryRegionTests(unittest.TestCase):
    def test_physical_intervals_and_empty_ranges(self):
        span = ByteRange(16, 32)
        self.assertTrue(span.overlaps(ByteRange(31, 48)))
        self.assertFalse(span.overlaps(ByteRange(32, 48)))
        self.assertFalse(span.overlaps(ByteRange(20, 20)))
        for args in ((-1, 0), (4, 3), (True, 2), (0, 1.5)):
            with self.assertRaises(ValueError): ByteRange(*args)

    def test_workspace_stages_use_ranges_and_preserve_scalar_dependencies(self):
        workspace = SimpleNamespace(workspace_bytes=256)
        first = effects(access('a', 0), workspace=workspace)
        second = effects(access('b', 128, 'workspace_store'), workspace=workspace)
        self.assertEqual(first.reads, {ByteRange(0, 4)})
        self.assertEqual(second.writes, {ByteRange(128, 132)})
        validate_reordering(first, second)
        validate_reordering(second, first)
        reused = access('a', 128, 'workspace_store')
        with self.assertRaisesRegex(ValueError, 'dependency'):
            validate_reordering(first, effects(reused, workspace=workspace))
        self.assertEqual(operand_stage(access('c', 4), workspace=workspace).reads, {ByteRange(4, 8)})

    def test_all_scalar_offsets_match_physical_overlap(self):
        workspace = SimpleNamespace(workspace_bytes=128)
        for a in range(0, 16, 2):
            for b in range(0, 16, 2):
                left = effects(access('left', a, dtype='f64'), workspace=workspace)
                right = effects(access('right', b, 'workspace_store'), workspace=workspace)
                conflict = max(a, b) < min(a + 8, b + 4)
                if conflict:
                    with self.assertRaisesRegex(ValueError, 'conflicting effects'):
                        validate_reordering(left, right)
                else:
                    validate_reordering(left, right)

    def test_element_units_vector_width_and_splat(self):
        workspace = SimpleNamespace(workspace_bytes=1024)
        cases = [('workspace_load', 'f64', {}, ByteRange(8, 16)),
                 ('pack_store', 'f32', {}, ByteRange(32, 36)),
                 ('pack_store4', 'v4f32', {}, ByteRange(32, 48)),
                 ('pack_store8halfs', 'v8u16', {}, ByteRange(8, 24)),
                 ('arm_load_i8', 'vi8', {}, ByteRange(8, 72)),
                 ('arm_load_f16', 'vf16', {}, ByteRange(8, 72)),
                 ('arm_load_bf16', 'vbf16', {}, ByteRange(8, 72)),
                 ('arm_workspace_load', 'vf32', {'splat': True}, ByteRange(32, 36)),
                 ('arm_workspace_load_i32', 'vi32', {'splat': False}, ByteRange(32, 96)),
                 ('arm_workspace_store', 'vf32', {}, ByteRange(32, 96))]
        for op, dtype, attrs, expected in cases:
            with self.subTest(op=op):
                actual = effects(access('v', 8, op, dtype, **attrs), workspace=workspace, vector_bytes=64)
                self.assertEqual(actual.reads | actual.writes, {expected})

    def test_unknown_bounds_and_external_aliases_stay_conservative(self):
        workspace = SimpleNamespace(workspace_bytes=256)
        known = effects(access('write', 200, 'workspace_store'), workspace=workspace)
        unknown = [access('negative', -1), access('outside', 256),
                   access('wide', 0, 'arm_load_i8', 'vi8'),
                   access('mixed', 0, 'arm_packed_load', 'vf32', input=0),
                   [Instruction('workspace_load', Value('dynamic', 'f32'), (Value('offset', 'i64'),))],
                   [Instruction('load', Value('external', 'f32'), attrs={'input': 0})]]
        for body in unknown:
            result = effects(body, workspace=workspace)
            self.assertEqual(result.reads, {'memory'})
            with self.assertRaisesRegex(ValueError, 'conflicting effects'):
                validate_reordering(result, known)
        other = SimpleNamespace(workspace_bytes=256)
        with self.assertRaisesRegex(ValueError, 'conflicting effects'):
            validate_reordering(effects(access('a', 0), workspace=other), known)

    def test_local_range_arithmetic_and_overflow(self):
        a, b, chosen = Value('a', 'i64'), Value('b', 'i64'), Value('chosen', 'i64')
        known = {a: (2, 4), b: (-3, -1)}
        for op, expected in [('add', (-1, 3)), ('sub', (3, 7)), ('mul', (-12, -2))]:
            self.assertEqual(integer_range(Instruction(op, chosen, (a, b)), known), expected)
        select = Instruction('select', chosen, (Value('pg', 'bool'), a, b))
        self.assertEqual(integer_range(select, known), (-3, 4))
        self.assertIsNone(integer_range(Instruction('add', chosen, (a, b)), {a: (2**63-1, 2**63-1), b: (1, 1)}))
        self.assertIsNone(integer_range(Instruction('idiv', chosen, (a, b)), known))
        workspace = SimpleNamespace(workspace_bytes=256)
        body = [Instruction('constant', a, attrs={'value': 16}),
                Instruction('constant', b, attrs={'value': 32}), select,
                Instruction('workspace_load', Value('result', 'f32'), (chosen,))]
        self.assertEqual(effects(body, workspace=workspace).reads, {ByteRange(16, 36)})

    def test_versions_or_allocation_names_do_not_prove_disjointness(self):
        workspace = SimpleNamespace(workspace_bytes=256)
        first = effects(access('old', 8, 'workspace_store', version=1), workspace=workspace)
        second = effects(access('new', 8, version=2), workspace=workspace)
        with self.assertRaisesRegex(ValueError, 'conflicting effects'):
            validate_reordering(first, second)

    def test_actual_lifetime_relocation_does_not_allow_reordering_versions(self):
        a, b, value = Value('a', 'i64'), Value('b', 'i64'), Value('value', 'f32')
        body = []
        for address, base in ((a, 0), (b, 64)):
            body.extend([Instruction('workspace_begin', attrs={'buffer': base}),
                         Instruction('constant', address, attrs={'value': base, '_workspace_base': base}),
                         Instruction('workspace_store', args=(address, value)),
                         Instruction('workspace_load', Value(address.name + '_read', 'f32'), (address,))])
        program = LoopProgram(Kernel('versions', input_tensor('x', (1,))),
                              Schedule(workspace_reuse=True), body, 1, workspace_bytes=128)
        relocated = plan_workspace(program, {0: dict(size=64, pinned=False),
                                             64: dict(size=64, pinned=False)})
        self.assertEqual(relocated.workspace_bytes, 64)
        self.assertEqual(relocated.allocations, ((0, 64, False), (0, 64, False)))
        first = effects(relocated.body[:3], workspace=relocated)
        second = effects(relocated.body[3:], workspace=relocated)
        self.assertEqual(first.writes, second.writes)
        with self.assertRaisesRegex(ValueError, 'conflicting effects'):
            validate_reordering(first, second)

    def test_invalid_context_is_not_a_proof(self):
        for width in (True, 0, 15, 17, 512):
            with self.assertRaises(ValueError): effects([], vector_bytes=width)
        for capacity in (-1, True, 1.5, None):
            with self.assertRaises(ValueError):
                effects([], workspace=SimpleNamespace(workspace_bytes=capacity))

    def test_pinned_preparation_rejects_overlapping_private_allocations(self):
        program = preparation_tests.PreparationTests().lower(preparation_tests.matrix('i8'))
        region = program.preparations[0]
        for allocation in ((region.buffer + 4, 64, False),
                           (region.buffer, region.size, False),
                           (region.buffer, region.size, True)):
            with self.assertRaisesRegex(ValueError, 'physical workspace'):
                validate_preparations(replace(program, allocations=program.allocations + (allocation,)))
        # Empty slots never occupy bytes, even when their base is inside a region.
        validate_preparations(replace(program, allocations=program.allocations + ((region.buffer + 4, 0, False),)))


if __name__ == '__main__': unittest.main()
