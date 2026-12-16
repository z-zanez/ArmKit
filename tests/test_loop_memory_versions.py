"""Byte-accurate loop-carried workspace analysis, not native overlap evidence."""

from itertools import product
import random
from types import SimpleNamespace
import unittest

from aks import Kernel, Schedule, input_tensor
from aks.lowering import Instruction, LoopProgram, Value
from aks.memory_regions import ByteRange, merge_byte_ranges, subtract_byte_ranges
from aks.pipeline_dependencies import effects, loop_carried_memory, validate_reordering
from aks.workspace import plan_workspace
from test_memory_regions import access


def edges(stages):
    return {(item.producer, item.consumer, byte)
            for item in loop_carried_memory(stages)
            for byte in range(item.region.start, item.region.stop)}


class LoopMemoryVersionTests(unittest.TestCase):
    def setUp(self):
        self.workspace = SimpleNamespace(workspace_bytes=256)

    def stage(self, body, **kwargs):
        return effects(body, workspace=self.workspace, **kwargs)

    def test_interval_union_and_subtraction_keep_holes(self):
        spans = (ByteRange(6, 8), ByteRange(0, 2), ByteRange(2, 3), ByteRange(5, 5))
        self.assertEqual(merge_byte_ranges(spans), (ByteRange(0, 3), ByteRange(6, 8)))
        self.assertEqual(subtract_byte_ranges(ByteRange(1, 9), spans),
                         (ByteRange(3, 6), ByteRange(8, 9)))
        self.assertEqual(subtract_byte_ranges(ByteRange(5, 5), spans), ())
        self.assertEqual(subtract_byte_ranges(ByteRange(0, 2), (ByteRange(0, 2),)), ())

    def test_reads_before_and_after_overwrite_are_distinct(self):
        write, read = access('write', 0, 'workspace_store'), access('read', 0)
        after = self.stage(write + read)
        before = self.stage(read + write)
        self.assertEqual(after.reads, before.reads)
        self.assertEqual(after.writes, before.writes)
        self.assertEqual(after.live_reads, frozenset())
        self.assertEqual(before.live_reads, {ByteRange(0, 4)})
        self.assertEqual(before.overwrites, (ByteRange(0, 4),))
        self.assertEqual(loop_carried_memory((after,)), ())
        self.assertEqual(edges((before,)), {(0, 0, b) for b in range(4)})
        # Killing an incoming value is not permission to reorder the write
        # against another stage's read of that same physical address.
        other = self.stage(access('other', 0))
        with self.assertRaisesRegex(ValueError, 'conflicting effects'):
            validate_reordering(after, other)

    def test_partial_writes_retain_untouched_old_bytes(self):
        body = (access('left', 0, 'workspace_store', 'i8') +
                access('right', 3, 'workspace_store', 'i8') + access('read', 0))
        stage = self.stage(body)
        self.assertEqual(stage.live_reads, {ByteRange(1, 3)})
        writer = self.stage(access('whole', 0, 'workspace_store'))
        self.assertEqual(edges((stage, writer)), {(1, 0, b) for b in (1, 2)})

    def test_full_overwrite_replaces_prior_loop_version(self):
        read = self.stage(access('read', 0))
        first = self.stage(access('first', 0, 'workspace_store'))
        last = self.stage(access('last', 0, 'workspace_store'))
        self.assertEqual(edges((read, first, last)), {(2, 0, b) for b in range(4)})
        self.assertEqual(loop_carried_memory((first, read, last)), ())
        untouched = self.stage(access('elsewhere', 32))
        self.assertEqual(loop_carried_memory((untouched, first)), ())

    def test_vector_masks_cover_only_guaranteed_active_prefix(self):
        for active in (-2, 0, 1, 3, 4, 8):
            count, pg = Value('count', 'i64'), Value('pg', 'vpred')
            address, value = Value('address', 'i64'), Value('value', 'vf32')
            body = [Instruction('constant', count, attrs={'value': active}),
                    Instruction('arm_predicate', pg, (count,)),
                    Instruction('constant', address, attrs={'value': 4}),
                    Instruction('arm_workspace_store', args=(pg, address, value))]
            stage = self.stage(body, vector_bytes=16)
            width = 4 * max(0, min(active, 4))
            self.assertEqual(stage.overwrites, (ByteRange(16, 16 + width),) if width else ())
            self.assertEqual(stage.writes, {ByteRange(16, 32)})
        full = self.stage([Instruction('arm_full_predicate', pg), *body[2:]], vector_bytes=16)
        self.assertEqual(full.overwrites, (ByteRange(16, 32),))
        unknown = self.stage(body[2:], vector_bytes=16)
        self.assertEqual(unknown.overwrites, ())
        older = self.stage(access('older', 16, 'workspace_store'))
        read = self.stage(access('reader', 16))
        self.assertEqual(edges((read, older, unknown)),
                         {(producer, 0, b) for producer in (1, 2) for b in range(16, 20)})

    def test_predicate_range_uses_lower_bound_not_upper_bound(self):
        low, high, count = (Value(name, 'i64') for name in ('low', 'high', 'count'))
        pg, address = Value('pg', 'vpred'), Value('address', 'i64')
        body = [Instruction('constant', low, attrs={'value': 1}),
                Instruction('constant', high, attrs={'value': 4}),
                Instruction('select', count, (Value('choose', 'bool'), low, high)),
                Instruction('arm_predicate', pg, (count,)),
                Instruction('constant', address, attrs={'value': 0}),
                Instruction('arm_workspace_store_i32', args=(pg, address, Value('value', 'vi32')))]
        self.assertEqual(self.stage(body, vector_bytes=16).overwrites, (ByteRange(0, 4),))

    def test_dynamic_address_bounding_box_is_not_an_overwrite(self):
        first, last, chosen = (Value(name, 'i64') for name in ('first', 'last', 'chosen'))
        body = [Instruction('constant', first, attrs={'value': 0}),
                Instruction('constant', last, attrs={'value': 16}),
                Instruction('select', chosen, (Value('choose', 'bool'), first, last)),
                Instruction('workspace_store', args=(chosen, Value('value', 'f32')))]
        stage = self.stage(body)
        self.assertEqual(stage.writes, {ByteRange(0, 20)})
        self.assertEqual(stage.overwrites, ())
        read = self.stage(access('read', 0))
        first_write = self.stage(access('older', 0, 'workspace_store'))
        self.assertEqual(edges((read, first_write, stage)),
                         {(p, 0, b) for p in (1, 2) for b in range(4)})

    def test_all_unconditional_store_widths(self):
        for op, dtype, expected in (
                ('workspace_store', 'f64', ByteRange(8, 16)),
                ('pack_store', 'f32', ByteRange(32, 36)),
                ('pack_store4', 'v4f32', ByteRange(32, 48)),
                ('pack_store16bytes', 'v16i8', ByteRange(8, 24)),
                ('pack_store8halfs', 'v8u16', ByteRange(8, 24))):
            with self.subTest(op=op):
                self.assertEqual(self.stage(access('write', 8, op, dtype)).overwrites, (expected,))

    def test_unknown_memory_context_and_conditional_regions_are_rejected(self):
        unknown = self.stage(access('outside', 256, 'workspace_store'))
        self.assertEqual(unknown.overwrites, ())
        for stage in (unknown, effects(access('no_context', 0)),
                      self.stage([Instruction('load', Value('external', 'f32'), attrs={'input': 0})])):
            with self.assertRaises(ValueError): loop_carried_memory((stage,))
        a = self.stage(access('a', 0))
        b = effects(access('b', 0), workspace=SimpleNamespace(workspace_bytes=256))
        with self.assertRaises(ValueError): loop_carried_memory((a, b))
        with self.assertRaises(ValueError):
            self.stage([Instruction('if', body=access('conditional', 0, 'workspace_store'))])
        self.assertEqual(loop_carried_memory(()), ())

    def test_actual_relocation_retains_physical_loop_dependency(self):
        body = []
        for name, base in (('a', 0), ('b', 64)):
            address = Value(name, 'i64')
            body.extend([Instruction('workspace_begin', attrs={'buffer': base}),
                         Instruction('constant', address, attrs={'value': base, '_workspace_base': base}),
                         Instruction('workspace_store', args=(address, Value(name + '_value', 'f32'))),
                         Instruction('workspace_load', Value(name + '_read', 'f32'), (address,))])
        program = LoopProgram(Kernel('version_ranges', input_tensor('x', (1,))),
                              Schedule(workspace_reuse=True), body, 1, workspace_bytes=128)
        relocated = plan_workspace(program, {0: dict(size=64, pinned=False), 64: dict(size=64, pinned=False)})
        self.assertEqual(relocated.workspace_bytes, 64)
        read = effects([relocated.body[3], relocated.body[5]], workspace=relocated)
        write = effects(relocated.body[:2], workspace=relocated)
        self.assertEqual(edges((read, write)), {(1, 0, b) for b in range(4)})

    def test_random_straight_line_versions_match_byte_oracle(self):
        rng = random.Random(9173)
        for _ in range(200):
            operations, stages = [], []
            for stage in range(rng.randrange(1, 7)):
                current, body = [], []
                for operation in range(rng.randrange(1, 6)):
                    write, offset, dtype = rng.choice((False, True)), rng.randrange(12), rng.choice(('i8', 'f32'))
                    current.append((write, offset, 1 if dtype == 'i8' else 4))
                    body += access(f's{stage}_v{operation}', offset,
                                   'workspace_store' if write else 'workspace_load', dtype)
                operations.append(current)
                stages.append(self.stage(body))
            contents, expected = {}, set()
            for iteration in range(2):
                for stage, current in enumerate(operations):
                    for write, offset, width in current:
                        for byte in range(offset, offset + width):
                            if write:
                                contents[byte] = (iteration, stage)
                            elif iteration and byte in contents and contents[byte][0] == 0:
                                expected.add((contents[byte][1], stage, byte))
            self.assertEqual(edges(stages), expected)

    def test_optional_writer_preserves_all_possible_previous_versions(self):
        read = self.stage(access('reader', 0))
        fixed = self.stage(access('fixed', 0, 'workspace_store'))
        optional = [self.stage(access(f'optional{i}', 0, 'arm_workspace_store', 'vf32'), vector_bytes=16)
                    for i in range(2)]
        result = edges((read, fixed, *optional))
        expected = set()
        for choices in product((False, True), repeat=2):
            writer = 1
            for i, active in enumerate(choices):
                if active: writer = i + 2
            expected.update((writer, 0, byte) for byte in range(4))
        self.assertEqual(result, expected)


if __name__ == '__main__': unittest.main()
