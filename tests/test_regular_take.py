import importlib.util
import unittest

import numpy as np

from aks import Kernel, arange, input_tensor, select


class RegularTakeTests(unittest.TestCase):
    @staticmethod
    def paired_graph(n, rows, shared=True):
        j = arange(n)
        packed = input_tensor('packed', (3, rows, n // 2), 'u8')
        weights = input_tensor('weights', (3, 1 if shared else rows, n))
        raw = packed.cast('i32').take(j // 2, -1)
        fields = ((raw >> ((j % 2) * 4)) & 15).cast('f32')
        return Kernel('broadcast_fields', (fields * weights).sum(-1, order='reassociated'))

    def test_lane_reuse_requires_an_invariant_operand_and_full_pairs(self):
        from aks import Schedule
        from aks.arm import lower_sve
        from aks.vector_phases import walk
        from test_auto_schedule import TARGET
        width = TARGET.sve_bits // 16
        schedule = Schedule(matrix_engine='sve', tile=(1, width, 1))
        for extra, shared, expected in ((0, True, 2), (2, True, 0), (0, False, 0)):
            graph = self.paired_graph(7 * width + extra, 17, shared)
            ir = lower_sve(graph, schedule, TARGET)
            self.assertEqual(sum(i.op == 'arm_unzip_i32' for i in walk(ir.body)), expected)

    def test_lane_reuse_native(self):
        import os
        if not os.environ.get('AKS_CC'):
            self.skipTest('native compiler unavailable')
        from aks import Schedule, Target
        from aks.runtime import Compiler
        rng = np.random.default_rng(329)
        width = Target.host().sve_bits // 16
        n = 7 * width
        graph = self.paired_graph(n, 17)
        schedule = Schedule(matrix_engine='sve', tile=(1, width, 1))
        data = rng.integers(0, 256, (3, 17, n // 2), dtype='u1')
        w = rng.integers(-100, 101, (3, 1, n), dtype='i4').astype('f4')
        compiler = Compiler()
        for backend in ('c', 'llvm'):
            exe = compiler.build(graph, backend=backend, schedule=schedule)
            for x, y in ((data, w), (data[:, ::-1], w[::-1, :, ::-1]), (data[::-1], w)):
                out = np.empty((3, 17), 'f4')
                run = exe.prepare(packed=x, weights=y, outputs=[out])
                for _ in range(2):
                    y[:, :, 0] += 1
                    run()
                    q = np.stack((x & 15, x >> 4), axis=-1).reshape(3, 17, n).astype('f4')
                    np.testing.assert_array_equal(out, (q * y).sum(-1))

    def test_product_rounding_proof(self):
        from aks import Schedule
        from aks.arm import lower_sve
        from aks.vector_phases import walk
        from test_auto_schedule import TARGET
        width = TARGET.sve_bits // 16
        n = 7 * width
        j = arange(n)
        x = input_tensor('x', (3, n), 'i32')
        offsets = input_tensor('offsets', (3, n))
        for bits, dtype, exact in ((13, 'f16', True), (14, 'f16', False), (8, 'f32', False)):
            scale = input_tensor('scale', (3, 7), dtype)
            factor = scale.cast('f32').take(j // width, -1)
            value = (x & ((1 << bits) - 1)).cast('f32') * factor - offsets
            graph = Kernel('weighted', value.sum(1, order='reassociated'))
            schedule = Schedule(matrix_engine='sve', tile=(1, width, 1))
            ir = lower_sve(graph, schedule, TARGET)
            self.assertEqual(any(i.op == 'arm_product_sub' for i in walk(ir.body)), exact)

    def test_shared_product_stays_live(self):
        from aks.lowering import Instruction, Value
        from aks.sve_reduction import _fold_exact_products
        pg = Value("pg", "vpred")
        a, b, c, product, result = (Value(name, "vf32") for name in "abcpr")
        body = [Instruction('arm_broadcast_half', a, (pg, Value("x", "f16"))),
                Instruction('arm_broadcast_half', b, (pg, Value("y", "f16"))),
                Instruction('arm_mul', product, (pg, a, b)),
                Instruction('arm_add', result, (pg, product, c))]
        use = Instruction('arm_store', args=(pg, Value('offset', 'i64'), product))
        branch = Instruction('if', args=(Value('test', 'bool'),), body=[use])
        _fold_exact_products(body + [branch], [result])
        self.assertEqual(body[-1].op, 'arm_add')
        _fold_exact_products(body, [result, product])
        self.assertEqual(body[-1].op, 'arm_add')
        _fold_exact_products(body, [result])
        self.assertEqual(body[-1].op, 'arm_fma')
        self.assertEqual(body[-1].args, (pg, c, a, b))
        self.assertNotIn(product, [op.result for op in body])

    def test_scaled_fields_native(self):
        import os
        if not os.environ.get('AKS_CC'):
            self.skipTest('native compiler unavailable')
        from aks import Schedule
        from aks.runtime import Compiler
        from aks.target import Target
        from aks.arm import lower_sve
        from aks.vector_phases import walk
        compiler = Compiler()
        target = Target.host()
        width = target.sve_bits // 16
        n = width * 5
        j = arange(n)
        packed = input_tensor('packed', (4, n // 2), 'u8')
        scale = input_tensor('scale', (4, 5), 'f16')
        bias = input_tensor('bias', (4, 5), 'f16')
        raw = packed.cast('i32').take(j // 2, -1)
        q = ((raw >> ((j % 2) * 4)) & 15).cast('f32')
        factors = scale.cast('f32').take(j // width, -1)
        offsets = bias.cast('f32').take(j // width, -1)
        graph = Kernel('scaled_fields', (q * factors - offsets).sum(-1))
        schedule = Schedule(matrix_engine='sve', tile=(1, width, 1))
        ir = lower_sve(graph, schedule, target)
        self.assertEqual(sum(i.op == 'arm_product_sub' for i in walk(ir.body)), 2)
        data = np.arange(2 * n, dtype='u1').reshape(packed.shape)
        scales = (np.arange(20, dtype='f2') - 11).reshape(scale.shape) / np.float16(8)
        biases = scales[::-1, ::-1]
        for backend in ('c', 'llvm'):
            exe = compiler.build(graph, backend=backend, schedule=schedule)
            for view in (data, data[:, ::-1]):
                out = np.empty((4,), dtype='f4')
                exe.prepare(packed=view, scale=scales, bias=biases, outputs=[out])()
                values = np.stack((view & 15, view >> 4), axis=-1).reshape(4, n).astype('f4')
                ref = values * scales.repeat(width, axis=1) - biases.repeat(width, axis=1)
                np.testing.assert_array_equal(out, ref.sum(axis=1))

    def test_widen_broadcast_half_native(self):
        import os
        if not os.environ.get('AKS_CC'):
            self.skipTest('native compiler unavailable')
        from pathlib import Path
        from aks import Schedule
        from aks.arm import lower_sve
        from aks.runtime import Compiler
        from aks.vector_phases import walk
        from test_auto_schedule import TARGET
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'broadcast_half')
        width = TARGET.sve_bits // 16
        schedule = Schedule(matrix_engine='sve', tile=(1, width, 1))
        x = input_tensor('x', (3, 7), 'f16')
        w = input_tensor('w', (3, 7 * width))
        expanded = x.cast('f32').take(arange(7 * width) // width, -1)
        graph = Kernel('weighted', (expanded * w).sum(1, order='reassociated'))
        ir = lower_sve(graph, schedule, TARGET)
        self.assertTrue(any(i.op == 'arm_broadcast_half' for i in walk(ir.body)))
        a = (np.arange(21, dtype='f2') - 11).reshape(x.shape) / np.float16(8)
        b = np.arange(3 * 7 * width, dtype='f4').reshape(w.shape) % 5
        for backend in ('c', 'llvm'):
            exe = compiler.build(graph, backend=backend, schedule=schedule)
            for view in (a, a[::-1, ::-1], np.broadcast_to(a[:, :1], a.shape)):
                out = np.empty((3,), dtype='f4')
                exe.prepare(x=view, w=b, outputs=[out])()
                np.testing.assert_array_equal(out, (np.repeat(view.astype('f4'), width, axis=1) * b).sum(1))

    def test_periodic_shift_is_constant_only_inside_a_field(self):
        from aks.sve_reduction import _chunk_shift
        from types import SimpleNamespace
        d = SimpleNamespace(lanes=8)
        i = arange(96)
        offset = ((i % 16) // 8) * 5
        self.assertEqual(_chunk_shift(d, offset, (None, 16, 0)), 0)
        self.assertEqual(_chunk_shift(d, offset, (None, 16, 8)), 5)
        self.assertIsNone(_chunk_shift(d, offset, (None, 16, 4)))
        self.assertIsNone(_chunk_shift(d, offset, (None, 24, 0)))
        self.assertIsNone(_chunk_shift(d, offset, None))

    def test_field_shift_precedes_interleave(self):
        from aks import Schedule
        from aks.arm import lower_sve
        from aks.vector_phases import walk
        from test_auto_schedule import TARGET
        lanes = TARGET.sve_bits // 32
        schedule = Schedule(matrix_engine='sve', tile=(1, lanes * 2, 1))
        length = 8 * lanes
        x = input_tensor('x', (3, length // 2), 'i8')
        j = arange(length)
        repeated = x.cast('i32').take(j // 2, -1)
        for period in (2, 3):
            field = ((repeated >> ((j % period) * 3)) & 7).cast('f32')
            program = lower_sve(Kernel('fields', field.sum(-1, order='reassociated')), schedule, TARGET)
            emitted = list(walk(program.body))
            shifts = [i for i in emitted if i.op == 'arm_shift_right_i32' and i.attrs['bits'] == 3]
            self.assertEqual(len(shifts), int(period == 2))
            if period == 2:
                pairs = [i for i in emitted if i.op == 'arm_zip_i32']
                self.assertEqual([i.attrs['half'] for i in pairs], [0, 1])
                self.assertEqual(pairs[0].args, pairs[1].args)
                self.assertNotEqual(*pairs[0].args)

    def test_signed_fields_native(self):
        import os
        if not os.environ.get('AKS_CC'):
            self.skipTest('native compiler unavailable')
        from aks import Schedule
        from aks.runtime import Compiler
        compiler = Compiler()
        raw = np.arange(-128, 127, dtype='i1').reshape(3, 85)
        x = input_tensor('x', raw.shape, 'i8')
        j = arange(170)
        expanded = x.cast('i32').take(j // 2, -1)
        field = ((expanded >> ((j % 2) * 3)) & 31).cast('f32')
        kernel = Kernel('signed_fields', (field * j.cast('f32')).sum(-1, order='reassociated'))
        for backend in ('c', 'llvm'):
            exe = compiler.build(kernel, backend=backend,
                                 schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1)))
            for view in (raw, raw[:, ::-1]):
                out = np.empty(3, dtype='f4')
                exe.prepare(x=view, outputs=[out])()
                ref = np.stack((view & 31, (view >> 3) & 31), axis=-1).reshape(3, 170)
                np.testing.assert_array_equal(out, (ref * np.arange(170)).sum(-1))

    def test_expanded_pairs_reuse_only_full_chunks(self):
        from aks import Schedule
        from aks.arm import lower_sve
        from aks.vector_phases import walk
        from test_auto_schedule import TARGET
        lanes = TARGET.sve_bits // 32
        schedule = Schedule(matrix_engine='sve', tile=(1, lanes * 2, 1))
        for blocks, tail in ((2, 0), (2, 3), (5, 0), (5, 3)):
            length = blocks * 2 * lanes + 2 * tail
            x = input_tensor('x', (1, 3, length // 2), 'u8')
            y = input_tensor('y', (1, 3, length))
            expanded = x.cast('i32').take(arange(length) // 2, -1)
            graph = Kernel('pair_sum', (expanded.cast('f32') * y).sum(-1, order='reassociated'))
            program = lower_sve(graph, schedule, TARGET)
            halves = [i.attrs['half'] for i in walk(program.body) if i.op == 'arm_zip_i32']
            self.assertEqual(halves, [0, 1])
            if blocks >= 4:
                groups = [i for i in walk(program.body) if i.op == 'reduce_group']
                self.assertTrue(any(g.attrs.get('unroll_count') == 2 for g in groups))
                loads = [i for g in groups for i in walk(g.body) if i.op == 'arm_packed_load']
                self.assertTrue(any(len(i.args) == 5 for i in loads))

    def test_repeated_sum_native(self):
        import os
        if not os.environ.get('AKS_CC'):
            self.skipTest('native compiler unavailable')
        from pathlib import Path
        from aks import Schedule
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'pair_sum')
        schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1))
        for length in (128, 138, 170):
            x = input_tensor('x', (1, 3, length // 2), 'u8')
            w = input_tensor('w', (1, 3, length))
            j = arange(length)
            bits = (x.cast('i32').take(j // 2, -1) >> ((j % 2) * 4)) & 15
            graph = Kernel('fields', (bits.cast('f32') * w).sum(-1, order='reassociated'))
            a = np.arange(3 * length // 2, dtype='u1').reshape(x.shape)
            b = np.arange(3 * length, dtype='f4').reshape(w.shape) % 31
            for backend in ('c', 'llvm'):
                exe = compiler.build(graph, backend=backend, schedule=schedule)
                for view in (a, a[:, ::-1, ::-1], np.broadcast_to(a[..., :1], a.shape)):
                    out = np.empty((1, 3), dtype='f4')
                    expected = np.stack((view & 15, view >> 4), axis=-1).reshape(b.shape)
                    for weights in (b, b[:, ::-1, ::-1], np.broadcast_to(b[..., :1], b.shape)):
                        exe.prepare(x=view, w=weights, outputs=[out])()
                        np.testing.assert_array_equal(out, (expected * weights).sum(-1))

    def test_masked_contiguous_read(self):
        from aks.sve_take import _masked_run
        from aks.arm import lower_sve
        from aks.vector_phases import walk
        from aks import Schedule
        from test_auto_schedule import TARGET
        i = arange(79)
        valid = i < 47
        ids = select(valid, select(valid, i, 0) + 8, 3)
        self.assertEqual(_masked_run(ids, 55)[1:], (8, 3))
        self.assertIsNone(_masked_run(ids, 54))
        self.assertIsNone(_masked_run(select(valid, i * 2, 0), 100))
        self.assertIsNone(_masked_run(select(valid, select(i < 12, i, 0), 3), 55))
        graph = Kernel('masked', input_tensor('x', (5, 11)).reshape(55).take(ids))
        program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(1, 16, 1)), TARGET)
        self.assertTrue(any(i.op == 'arm_gather' and i.attrs.get('unit_stride')
                            for i in walk(program.body)))

    def test_masked_contiguous_native(self):
        import os
        if not os.environ.get('AKS_CC'):
            self.skipTest('native compiler unavailable')
        from aks import jit
        for backend in ('c', 'llvm'):
            @jit(backend=backend)
            def lookup(x):
                i = arange(79)
                ok = (i < 47) & (i % 5 < 4)
                j = select(ok, i, 0)
                return x.reshape(55).take(select(ok, j + 8, 3))
            with lookup:
                pos = np.arange(79)
                ids = np.where((pos < 47) & (pos % 5 < 4), pos + 8, 3)
                for dtype in ('f2', 'f4', 'i4', 'i1', 'u1'):
                    x = np.arange(55, dtype=dtype).reshape(5, 11)
                    for data in (x, x[:, ::-1]):
                        np.testing.assert_array_equal(lookup(data), data.ravel()[ids])

    def test_scalar_take_elides_only_proven_guards(self):
        from aks.lowering import lower
        from aks.segmented import primitive
        from aks.vector_phases import walk
        table = input_tensor('table', (3, 7, 5))
        dynamic = input_tensor('ids', (17,), 'i32')
        scores = input_tensor('scores', (2, 7))
        top = scores.topk(2, axis=1)[1]
        def conditions(output):
            program = lower(Kernel('lookup', output))
            return sum(i.op == 'if_value' and i.result.dtype == 'f32'
                       for i in walk(program.body))
        def guard_count(src, ids):
            # Top-k has its own predicated initialization, independent of take.
            return conditions(primitive('take', src, ids, 1)) - conditions(ids)
        self.assertEqual(guard_count(table, arange(17) % 7), 0)
        self.assertGreater(guard_count(table, arange(17) % 8), 0)
        self.assertGreater(guard_count(table, dynamic), 0)
        self.assertEqual(guard_count(table, top), 0)
        self.assertGreater(guard_count(table[:, :2, :], top), 0)

    def test_masked_quotient_and_remainder_bound_linear_neighbors(self):
        from aks.static_indices import in_bounds
        for width in (3, 11, 24):
            size = 5 * width
            i = arange(size)
            inside = ((i // width) + 1 < 5) & ((i % width) + 1 < width)
            base = select(inside, i, 0)
            self.assertTrue(in_bounds(select(inside, base + width + 1, 0), size))
            self.assertFalse(in_bounds(select(inside, base + width + 2, 0), size))
        # Wrapped arithmetic and masks on other lanes cannot constrain i.
        i = arange(8)
        wrapped = (i // 2 + 2147483647) < 0
        self.assertFalse(in_bounds(select(wrapped, i + 1, 0), 8))
        other = (i[::-1] // 2) < 3
        self.assertFalse(in_bounds(select(other, i + 1, 0), 8))

    def test_bounded_lookup_of_pointwise_values_vectorizes_before_count(self):
        from aks.arm import lower_sve
        from aks.assertions import KernelAssertionError
        from aks.compiler_pipeline import plan_source
        from aks.vector_phases import walk
        from test_auto_schedule import TARGET, offline_compiler
        x = input_tensor('x', (53,), 'i32')
        positions = arange(89) % 53
        valid = (x > 2) & x.ne(11)
        graph = Kernel('matches', valid.take(positions).cast('i32').sum(0))
        for backend in ('c', 'llvm'):
            cc = offline_compiler()
            schedule, _ = plan_source(graph, cc, TARGET, backend, None, allow_host_queries=False)
            program = lower_sve(graph, schedule, TARGET)
            counts = {i.op for i in walk(program.body)}
            self.assertIn('arm_count_true', counts)
            self.assertIn('arm_gather', counts)
            self.assertNotIn('arm_lane_predicate', counts)
            self.assertEqual(program.workspace_bytes, 0)
        unchecked = input_tensor('ids', (89,), 'i32')
        checked = Kernel('checked', valid.take(unchecked).cast('i32').sum(0))
        self.assertIn('bounds_check', {n.op for n in checked.nodes})
        data = np.arange(53, dtype='i4')
        with self.assertRaises(KernelAssertionError):
            checked.interpret(x=data, ids=np.full(89, 53, 'i4'))

    def test_separately_written_coordinates_share_only_matching_bounds(self):
        x = input_tensor('samples', (47,))
        i = arange(47)
        start = (i // 2) * 2
        mask = start + 1 < 47
        index = select(mask, start + 1, 0)
        graph = Kernel('neighbor', x.take(index))
        self.assertNotIn('bounds_check', {n.op for n in graph.nodes})
        data = np.arange(47, dtype='f4')[::-1]
        expected = np.minimum(np.arange(47) // 2 * 2 + 1, 47) % 47
        np.testing.assert_array_equal(graph.interpret(samples=data)[0], data[expected])
        shifted = select(mask, start + 3, 0)
        self.assertEqual(x.take(shifted).op, 'after')

    def test_repeated_contiguous_chunks_across_axes_and_strides(self):
        from aks.segmented import repeated_chunk_view
        for width, copies in ((3, 2), (5, 3), (16, 2)):
            data = np.arange(2 * width * 4 * 3, dtype='f4').reshape(2, 4 * width, 3)[:, ::-1, :]
            x = input_tensor('x', data.shape)
            ids = arange(4 * width * copies)
            index = ids % width + width * (ids // (width * copies))
            result = repeated_chunk_view(x, index, 1)
            self.assertIsNotNone(result)
            graph = Kernel('repeat_chunks', result)
            self.assertNotIn('take', {v.op for v in graph.nodes})
            expected = np.repeat(data.reshape(2, 4, 1, width, 3), copies, axis=2)
            np.testing.assert_array_equal(graph.interpret(x=data)[0], expected.reshape(result.shape))
            for irregular in (ids % width + width * (ids // (width * copies - 1)),
                              (ids + 1) % width + width * (ids // (width * copies))):
                self.assertIsNone(repeated_chunk_view(x, irregular, 1))

    def test_computed_positions_retain_source_extent_and_effects(self):
        scores = input_tensor('scores', (2, 7))
        data = input_tensor('data', (7, 3))
        weights = np.arange(21, dtype='f4').reshape(7, 3)
        values = np.array([[1, 9, 9, 6, np.nan, 7, 3], [1, 5, 4, 2, 3, 6, 8]], dtype='f4')
        for index in (scores.topk(2, axis=1)[1], scores.sort(axis=1)[1][:, :2],
                      scores.argmax(1), scores.argmin(1, keepdims=True)):
            selected = data.take(index)
            self.assertEqual(selected.op, 'take')
            positions, = Kernel('positions', index).interpret(scores=values)
            found, = Kernel('lookup', selected).interpret(scores=values, data=weights)
            np.testing.assert_array_equal(found, weights[positions])
            self.assertEqual(data[:2].take(index).op, 'after')
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        effect = assertion(as_tensor(0, 'i32'), as_tensor(False, 'bool'), 'invalid scores', 'test')
        guarded = after(effect, scores).topk(2, axis=1)[1]
        self.assertEqual(data.take(guarded).op, 'after')

    def test_masked_coordinates_prove_bounds_without_transferring_lane_facts(self):
        x = input_tensor('x', (2, 15))
        row = arange(-1, 4).reshape(5, 1)
        col = arange(-2, 5).reshape(1, 7)
        valid = (row >= 0) & (row < 3) & (col >= 0) & (col < 5)
        index = select(valid, row * 5 + col, 0).reshape(35)
        result = x.take(index, 1)
        graph = Kernel('safe', result)
        self.assertEqual(result.op, 'take')
        self.assertNotIn('bounds_check', {n.op for n in graph.nodes})
        values = np.arange(30, dtype='f4').reshape(2, 15)[:, ::-1]
        r, c = np.arange(-1, 4)[:, None], np.arange(-2, 5)[None, :]
        expected = np.where((r >= 0) & (r < 3) & (c >= 0) & (c < 5), r*5+c, 0)
        np.testing.assert_array_equal(graph.interpret(x=values)[0], values[:, expected.ravel()])
        v = arange(-1, 3)
        unsafe = select(v >= 0, v[::-1], 0)
        self.assertEqual(x.take(unsafe, 1).op, 'after')
        self.assertEqual(x.take(select(valid, row * 8 + col, 0).reshape(35), 1).op, 'after')

    def test_indexed_flattened_suffix_guards_actual_input_strides(self):
        from aks import Schedule
        from aks.arm import lower_sve
        from aks.arm_codegen import VectorCEmitter
        from aks.vector_phases import walk
        from test_auto_schedule import TARGET
        source = input_tensor('x', (2, 3, 5))
        index = input_tensor('idx', (7,), 'i32')
        graph = Kernel('read_rows', source.reshape(2, 15).take(index, axis=1))
        program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(1, 16, 1)), TARGET)
        reads = [i for i in walk(program.body) if i.attrs.get('input_offset')]
        self.assertTrue(reads)
        self.assertTrue(all(i.attrs['index_extent'] == 15 for i in reads))
        self.assertIn('svld1_gather_s32index_f32', VectorCEmitter().emit(program))
        self.assertIn('bounds_check', {n.op for n in graph.nodes})

    def test_repeated_axis_and_strided_source(self):
        values = np.arange(60, dtype='f4').reshape(3, 4, 5)[:, ::-1, :]
        source = input_tensor('x', values.shape)
        for axis in (0, 1, -1):
            for repeats in (1, 3, 7):
                n = values.shape[axis] * repeats
                result = source.take(arange(n) // repeats, axis)
                kernel = Kernel('regular', result)
                self.assertFalse(any(op.op in ('take', 'bounds_check') for op in kernel.nodes))
                np.testing.assert_array_equal(kernel.interpret(x=values)[0],
                                              np.repeat(values, repeats, axis=axis))

    def test_short_repeats_lower_to_one_register_lookup(self):
        from aks import Schedule
        from aks.arm import lower_sve
        from aks.vector_phases import walk
        from test_auto_schedule import TARGET
        for dtype in ('i32', 'f32'):
            source = input_tensor('x', (3, 19), dtype)
            for repeat in (2, 4, 8):
                result = source.take(arange(19 * repeat) // repeat, -1)
                for start in (0, 1):
                    kernel = Kernel('repeat_row', result[:, start:])
                    program = lower_sve(kernel, Schedule(matrix_engine='sve', tile=(1, 16, 1)), TARGET)
                    self.assertTrue(any(i.op == 'arm_table_i32' for i in walk(program.body)))

    def test_full_vectors_read_one_scale_and_crossing_vectors_guard_both(self):
        from unittest.mock import patch
        from aks import Schedule, reshape_vectors
        from aks.arm import lower_sve
        from aks.vector_phases import walk
        from test_auto_schedule import TARGET

        lanes = TARGET.sve_bits // 32
        schedule = Schedule(matrix_engine='sve', tile=(1, lanes * 2, 1))
        source = input_tensor('x', (3, 7))
        for repeat in (lanes, 2 * lanes, lanes + 3):
            expanded = source.take(arange(7 * repeat) // repeat, -1)
            weights = input_tensor('w', expanded.shape)
            graph = Kernel('weighted_sum', (expanded * weights).sum(1, order='reassociated'))
            seen = []
            original = reshape_vectors._repeated_row

            def inspect(driver, node, indices, predicate, body, cache):
                start = len(body)
                value = original(driver, node, indices, predicate, body, cache)
                if value is not None and ('full_chunk', indices[-1], predicate) in cache:
                    seen.append([i.op for i in walk(body[start:])])
                return value

            with patch.object(reshape_vectors, '_repeated_row', inspect):
                lower_sve(graph, schedule, TARGET)
            self.assertTrue(seen)
            for ops in seen:
                self.assertNotIn('reduce', ops)
                self.assertEqual(ops.count('if_value'), 0 if repeat % lanes == 0 else 2)

    def test_affine_slice_and_unproved_indices(self):
        source = input_tensor('x', (2, 7))
        result = source.take(arange(1, 9, 3), 1)
        self.assertEqual(result.op, 'after')  # The final index is 7.
        kernel = Kernel('strided', source.take(arange(1, 7, 3), 1))
        values = np.arange(14, dtype='f4').reshape(2, 7)
        np.testing.assert_array_equal(kernel.interpret(x=values)[0], values[:, 1:7:3])
        self.assertNotIn('take', {node.op for node in kernel.nodes})
        runtime = input_tensor('index', (3,), 'i32')
        self.assertEqual(source.take(runtime, 1).op, 'after')

    @unittest.skipUnless(importlib.util.find_spec('llvmlite'), 'LLVM bindings required')
    def test_signed_and_unsigned_rows_use_widening_loads(self):
        from llvmlite import binding
        from aks import Schedule, Target
        from aks.arm import lower_sve
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter

        binding.initialize_all_targets()
        binding.initialize_all_asmprinters()
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        machine = binding.Target.from_triple(target.triple).create_target_machine(features='+sve')
        index = input_tensor('rows', (4,), 'i32')
        rows = np.array([2, 0, 2, 1], dtype='i4')
        for dtype, load in (('i8', 'svld1sb'), ('u8', 'svld1ub')):
            source = input_tensor('x', (3, 35), dtype)
            kernel = Kernel('rows', source.take(index).cast('f32'))
            values = (np.arange(105) + 155).astype(source.dtype.numpy_name).reshape(3, 35)[:, ::-1]
            np.testing.assert_array_equal(kernel.interpret(x=values, rows=rows)[0], values[rows])
            program = lower_sve(kernel, Schedule(matrix_engine='sve', tile=(1, 16, 1)), target)
            self.assertIn(load, VectorCEmitter().emit(program))
            module = binding.parse_assembly(VectorLLVMEmitter().emit(program))
            module.verify()
            self.assertTrue(machine.emit_object(module))

    def test_interleaved_fields_are_views_of_original_storage(self):
        source = input_tensor('x', (2, 3, 5))
        values = np.arange(30, dtype='f4').reshape(source.shape)[:, ::-1, ::-1]
        for flattened in (source.reshape(2, 15), source.reshape(30)):
            count = flattened.shape[-1] // 5
            for position in (0, 2, 4):
                result = flattened.take(5 * arange(count) + position, -1)
                kernel = Kernel('field', result)
                self.assertNotIn('take', {node.op for node in kernel.nodes})
                field, = [node for node in kernel.nodes if node.op == 'index']
                self.assertIs(field.args[0], source)
                np.testing.assert_array_equal(kernel.interpret(x=values)[0],
                                              values[..., position].reshape(result.shape))
        wrapped = (arange(4) + (2**31 - 2)) - (2**31 - 2)
        self.assertEqual(source.take(wrapped, -1).op, 'after')
