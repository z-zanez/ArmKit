import os
import unittest
from dataclasses import replace

import numpy as np

from aks import Kernel, arange, input_tensor
from aks.compiler_pipeline import plan_source
from aks.sme_converted_panel import schedule_for
from test_auto_schedule import TARGET, offline_compiler


def operands(m, n, k):
    left = input_tensor('left', (m, k))
    right = input_tensor('right', (n, k), 'i8')
    scale = input_tensor('scale', (n, 1))
    return left, right.cast('f32') * scale


def packed_product(a, b, scale, bias):
    j = arange(0, 160)
    q = (b.cast('i32').take(j // 2, axis=1) >> (j % 2 * 4)) & 15
    rhs = (q.cast('f32') - 8.0) * scale.take(j // 32, axis=1)
    return a @ rhs.transpose(1, 0) + bias


def row_product(a, b, scale, bias):
    j = arange(0, 160)
    q = (b.cast('i32').take(j // 2, axis=1) >> (j % 2 * 4)) & 15
    return a @ ((q.cast('f32') - 8.0) * scale).transpose(1, 0) + bias


def scaled_bytes(a, b, scale, bias):
    return a @ (b.cast('f32') * scale).transpose(1, 0) + bias


def grouped_product(a, a_scale, b, b_scale):
    left = a.reshape(1, 8, 24).cast('f32') * a_scale.cast('f32').reshape(1, 8, 1)
    right = b.reshape(128, 8, 24).cast('f32') * b_scale.cast('f32').reshape(128, 8, 1)
    return left.reshape(1, 192) @ right.reshape(128, 192).T


def scaled_panel_product(a, b, scale):
    rhs = b.reshape(320, 7, 20).cast('f32') * scale.cast('f32').reshape(320, 7, 1)
    return a @ rhs.reshape(320, 140).T


def widened_product(a, b, scale, offset):
    j = arange(0, 160)
    codes = (b.cast('i32').take(j // 2, axis=1) >> (j % 2 * 4)) & 15
    rhs = codes.cast('f32') * scale.cast('f32').take(j // 32, axis=1)
    return a.cast('f32') @ (rhs - offset.cast('f32').take(j // 32, axis=1)).T


class ConvertedPanelTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_streamed_panels_refresh_with_widened_row(self):
        from unittest.mock import patch
        from aks import ExecutionResources, Target, bfloat16_dtype, jit
        from aks.buffer_guard import prepare_native_serial_dispatch
        rng = np.random.default_rng(721)
        target = Target.host()
        n = 12 * (target.sme_bits // 32)
        domain = ExecutionResources(target, 1, 64 * 1024)
        for backend in ('c', 'llvm'):
            for dtype in (bfloat16_dtype(), np.float16):
                a = rng.normal(size=(1, 160)).astype(dtype)
                b = rng.integers(0, 256, (n, 80), dtype='u1')
                scale = rng.normal(size=(n, 5)).astype('f2')
                offset = rng.normal(size=(n, 5)).astype('f2')
                with jit(widened_product, backend=backend, resources=domain) as fn:
                    raw = fn.compile(a, b, scale, offset)
                    states = []
                    def attach(compiler, call, **kwargs):
                        if kwargs.get('dependencies'):
                            states.append(call.workspace.view('i4'))
                        return prepare_native_serial_dispatch(compiler, call, **kwargs)
                    with patch('aks.buffer_guard.prepare_native_serial_dispatch', side_effect=attach):
                        with fn.prepare(a, b, scale, offset) as prepared:
                            self.assertEqual(len(states), 1)
                            for value, hit in ((None, 0), (a, 1), (b, 0), (offset, 0), (scale, 0), (None, 1)):
                                if value is not None:
                                    value.view('u1').flat[-2] ^= 1
                                ref = raw(a, b, scale, offset)
                                np.testing.assert_array_equal(prepared().view('u4'), ref.view('u4'))
                                self.assertEqual(states[0][0], hit)

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_block_factors_remain_ordered_and_refresh(self):
        from unittest.mock import patch
        from aks import ExecutionResources, Target, jit
        from aks.buffer_guard import prepare_native_serial_dispatch

        rng = np.random.default_rng(166)
        domain = ExecutionResources(Target.host(), 1, 64 * 1024)
        a = rng.integers(-128, 128, (1, 192), dtype='i1')
        b = rng.integers(-128, 128, (128, 192), dtype='i1')
        sx = rng.normal(size=(1, 8)).astype('f2')
        sy = rng.normal(size=(128, 8)).astype('f2')
        for backend in ('c', 'llvm'):
            with jit(grouped_product, backend=backend, resources=domain) as fn:
                raw = fn.compile(a, sx, b, sy)
                states = []

                def attach(compiler, call, **kwargs):
                    if kwargs.get('dependencies'):
                        states.append(call.workspace.view('i4'))
                    return prepare_native_serial_dispatch(compiler, call, **kwargs)

                with patch('aks.buffer_guard.prepare_native_serial_dispatch', side_effect=attach):
                    with fn.prepare(a, sx, b, sy) as prepared:
                        self.assertEqual(len(states), 1)
                        for value, hit in ((None, 0), (a, 1), (sx, 1), (b, 0), (sy, 0), (None, 1)):
                            if value is not None:
                                value.view('u1').flat[-2] ^= 1
                            ref = raw(a, sx, b, sy)
                            np.testing.assert_array_equal(prepared().view('u4'), ref.view('u4'))
                            self.assertEqual(states[0][0], hit)

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_panel_lookahead_observes_byte_changes_and_rebinding(self):
        from aks import ExecutionResources, Target, jit

        rng = np.random.default_rng(671)
        domain = ExecutionResources(Target.host(), 1, 64 * 1024)
        a = rng.normal(size=(1, 140)).astype('f4')
        scale = rng.normal(size=(320, 7)).astype('f2')
        data = rng.integers(-128, 128, 320 * 140 + 1, dtype='i1')
        b = data[1:].reshape(320, 140)
        for backend in ('c', 'llvm'):
            with jit(scaled_panel_product, backend=backend, resources=domain) as fn:
                raw = fn.compile(a, b, scale)
                with fn.prepare(a, b, scale) as prepared:
                    for rows in ((), (0,), (159,), (319,), (1, 110, 250, 318), ()):
                        for r in rows:
                            b[r, [0, 69, -1]] ^= np.int8(-128)
                        np.testing.assert_array_equal(prepared().view('u4'), raw(a, b, scale).view('u4'))
                for matrix in (b, -b, b):
                    np.testing.assert_array_equal(fn(a, matrix, scale).view('u4'), raw(a, matrix, scale).view('u4'))

    def test_block_factor_requires_matching_axes_and_budget(self):
        from aks.sme_converted_panel import _group_bytes, _retention_inputs
        a = input_tensor('a', (1, 192), 'i8')
        b = input_tensor('b', (128, 192), 'i8')
        sx = input_tensor('sx', (1, 8), 'f16')
        sy = input_tensor('sy', (128, 8), 'f16')
        kernel = Kernel('grouped', grouped_product(a, sx, b, sy))
        schedule = schedule_for(kernel, TARGET)
        self.assertIsNotNone(schedule)
        self.assertEqual(_retention_inputs(kernel, schedule, TARGET, 256 * 1024), (2, 3))
        self.assertFalse(_retention_inputs(kernel, schedule, TARGET, 1024))
        values = b.reshape(128, 24, 8).cast('f32')
        other_axis = sy.cast('f32').reshape(128, 1, 8)
        self.assertIsNone(_group_bytes((values * other_axis).reshape(128, 192)))

    def test_byte_factor_requires_exact_range_and_row_broadcast(self):
        from aks.sme_converted_panel import _byte_factors
        q = input_tensor('q', (96, 160), 'i32')
        scale = input_tensor('scale', (96, 1))
        for mask, zero, allowed in ((255, 128., True), (255, 127., False),
                                    (127, 129., False), (15, 7.5, False), (7, 3., True)):
            w = (q & mask).cast('f32') - zero
            self.assertEqual(_byte_factors(w * scale) is not None, allowed)
            self.assertIsNone(_byte_factors(w * input_tensor('per_item', w.shape)))
        self.assertIsNone(_byte_factors(q.cast('f32') * scale))

    def test_retention_requires_complete_panels_and_space_for_snapshots(self):
        from aks.sme_converted_panel import _retention_inputs
        for m, n, fits in ((3, 96, True), (1, 96, True), (1, 95, False), (6, 95, False), (17, 96, False)):
            g = Kernel('guarded', packed_product(input_tensor('a', (m, 160)),
                       input_tensor('b', (n, 80), 'u8'), input_tensor('scale', (n, 5)),
                       input_tensor('bias', (n,))))
            schedule = schedule_for(g, TARGET)
            self.assertIsNotNone(schedule)
            self.assertEqual(_retention_inputs(g, schedule, TARGET, 256 * 1024), (1, 2) if fits else ())
            self.assertFalse(_retention_inputs(g, schedule, TARGET, n * 160 * 4))
            self.assertFalse(_retention_inputs(g, schedule, TARGET, None))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_prepared_private_panels_refresh_only_converted_operands(self):
        for m, n in ((3, 96), (1, 96), (1, 128)):
            with self.subTest(m=m, n=n):
                self._check_private_panel(m, n)

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_byte_panels_rebind_and_keep_signed_extremes(self):
        for op in (row_product, scaled_bytes):
            for m, n in ((1, 128), (5, 96)):
                with self.subTest(op=op.__name__, m=m, n=n):
                    self._check_private_panel(m, n, op)

    def _check_private_panel(self, m, n, op=packed_product):
        from aks import ExecutionResources, Target, jit
        from aks.cache_locality import private_l2_bytes
        from unittest.mock import patch
        from aks.buffer_guard import prepare_native_serial_dispatch
        rng = np.random.default_rng(919)
        a = rng.normal(size=(m, 160)).astype('f4')
        b = rng.integers(0, 256, size=(n, 80), dtype='u1')
        if op is scaled_bytes:
            b = rng.integers(-128, 128, size=(n, 160), dtype='i1')
            b[0, :2] = [-128, 127]
        scale = rng.normal(size=(n, 5 if op is packed_product else 1)).astype('f4')
        bias = rng.normal(size=n).astype('f4')
        target = Target.host()
        domain = ExecutionResources(target, 1, private_l2_bytes(target))
        for backend in ('c', 'llvm'):
            with jit(op, backend=backend, resources=domain) as fn:
                compiled = fn.compile(a, b, scale, bias)
                bound = []
                def attach(compiler, call, **kwargs):
                    if kwargs.get('dependencies'):
                        bound.append(call.workspace.view('i4'))
                    return prepare_native_serial_dispatch(compiler, call, **kwargs)
                with patch('aks.buffer_guard.prepare_native_serial_dispatch', side_effect=attach):
                    with fn.prepare(a, b, scale, bias) as p, compiled.prepare(a, b, scale, bias) as q:
                        self.assertEqual(len(bound), 2)
                        if op is not packed_product:
                            self.assertLess(bound[0].nbytes, n * 160 * 4)
                        for data, reuse in ((None, 0), (a, 1), (bias, 1), (b, 0), (scale, 0), (None, 1)):
                            if data is not None:
                                data.view('u1').flat[-1 if data is b else 0] ^= 1
                            ref = compiled(a, b, scale, bias)
                            np.testing.assert_array_equal(p().view('u4'), ref.view('u4'))
                            self.assertEqual(bound[0][0], reuse)
                            np.testing.assert_array_equal(q().view('u4'), ref.view('u4'))
                            self.assertEqual(bound[1][0], reuse)
                        with fn.prepare(a, b[:, ::-1], scale, bias) as rev:
                            np.testing.assert_array_equal(rev(), compiled(a, b[:, ::-1], scale, bias))
                        scratch = np.empty(compiled.executable.workspace_bytes, dtype='u1')
                        with fn.prepare(a, b, scale, bias, workspace=scratch) as explicit:
                            np.testing.assert_array_equal(explicit(), compiled(a, b, scale, bias))
                        self.assertEqual(len(bound), 2)
                first = fn(a, b, scale, bias)
                saved = first.copy()
                changed = b.copy()
                changed[0, 0] ^= 1
                for weights in (changed, b, b.copy()):
                    other = fn(a, weights, scale, bias)
                    np.testing.assert_array_equal(other.view('u4'), compiled(a, weights, scale, bias).view('u4'))
                    self.assertFalse(np.shares_memory(first, other))
                np.testing.assert_array_equal(first.view('u4'), saved.view('u4'))

    def test_left_interleave_requires_complete_vectors(self):
        from aks.sme_converted_panel import lower
        from aks.vector_phases import walk
        for bits in (128, 256, 512):
            target = replace(TARGET, sve_bits=bits)
            lanes = bits // 32
            for rows, k, active in ((2, lanes*8, True), (lanes, lanes*8, True),
                                    (3, lanes*8, False), (2, lanes*8+1, False),
                                    (lanes*2, lanes*8, False), (1, lanes*8, False)):
                a, w = operands(rows, 8*lanes+41, k)
                graph = Kernel('zip_left', a @ w.T)
                schedule = schedule_for(graph, target)
                self.assertIsNotNone(schedule)
                ops = [op.op for op in walk(lower(graph, schedule, target).body)]
                self.assertEqual('arm_zip_i32' in ops, active, (bits, rows, k))
                if active:
                    self.assertNotIn('arm_scatter_store', ops)
                    self.assertGreaterEqual(ops.count('arm_workspace_store_i32'), rows)
                    self.assertEqual(ops.count('arm_workspace_store_i32') % rows, 0)

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_interleaved_left_preserves_order_and_signed_strides(self):
        from aks.runtime import Compiler
        from aks.target import Target
        from test_sme_widened_operand import ordered_reference
        compiler, target = Compiler(), Target.host()
        lanes = target.sve_bits // 32
        rng = np.random.default_rng(244)
        for rows in sorted({2, lanes // 2, lanes}):
            n, k = 5*lanes+3, 3*lanes
            a, w = operands(rows, n, k)
            graph = Kernel('ordered_interleave', a @ w.T)
            raw = rng.integers(-128, 128, w.shape, dtype='i1')
            scale = rng.normal(size=(n, 1)).astype('f4')
            left = rng.normal(size=(rows, k*2)).astype('f4')
            for backend in ('c', 'llvm'):
                schedule, stages = plan_source(graph, compiler, target, backend, None)
                self.assertIsNone(stages)
                exe = compiler.build(graph, backend=backend, schedule=schedule)
                for src in (left[:, :k], left[::-1, ::-2]):
                    out = np.empty((rows, n), dtype='f4')
                    exe.prepare(left=src, right=raw, scale=scale, outputs=[out])()
                    ref = ordered_reference(src, (raw.astype('f4') * scale).T)
                    np.testing.assert_array_equal(out.view('u4'), ref.view('u4'))

    def test_centering_uses_the_streaming_index_range(self):
        width = TARGET.sme_bits // 32
        n, k = 6 * width, 8 * width
        a = input_tensor('a', (1, k))
        b = input_tensor('b', (n, k // 2), 'u8')
        j = arange(k)
        raw = b.cast('i32').take(j // 2, 1) >> (j % 2 * 4)
        for mask, bias, expected in ((width - 1, 3.0, True), (2 * width - 1, 3.0, False),
                                     (width - 1, 1.5, False), (7, 2.0, True)):
            rhs = (raw & mask).cast('f32') - bias
            graph = Kernel('centering', a @ rhs.T)
            target = replace(TARGET, sve_bits=256)
            for backend in ('c', 'llvm'):
                compiler = offline_compiler()
                sched = schedule_for(graph, target)
                self.assertIsNotNone(sched)
                src, _, _ = compiler._source(graph, backend, sched, target)
                marker = 'svtbl_s32' if backend == 'c' else 'llvm.aarch64.sve.tbl.nxv4i32'
                self.assertEqual(marker in src, expected, (mask, bias, backend))

    def test_interleaving_requires_uniform_side_input(self):
        from aks.lowering import Instruction, Value
        from aks.sme_converted_panel import _separate_banks
        pg = Value('full', 'vpred')
        lo, hi = Value('lo', 'vi32'), Value('hi', 'vi32')
        factor = Value('factor', 'vf32')
        body = [Instruction('arm_splat', factor, (Value('scalar', 'f32'),))]
        for half in (0, 1):
            packed = Value(f'pair{half}', 'vi32')
            widened = Value(f'widened{half}', 'vf32')
            result = Value(f'result{half}', 'vf32')
            body.extend([
                Instruction('arm_zip_i32', packed, (lo, hi), {'half': half}),
                Instruction('arm_cast', widened, (pg, packed), {'source': 'i32', 'target': 'f32'}),
                Instruction('arm_mul', result, (pg, widened, factor)),
                Instruction('arm_za_write', args=(pg, Value('row', 'i64'), result), attrs={'tile': half}),
            ])
        split = _separate_banks(body, pg)
        self.assertEqual([op.args[1] for op in split if op.op == 'arm_cast'], [lo, hi])
        self.assertFalse(any(op.op == 'arm_zip_i32' for op in split))
        body[0] = Instruction('arm_gather', factor, (pg, Value('idx', 'vi32')))
        self.assertIsNone(_separate_banks(body, pg))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_single_row_chunk_banks_and_masked_export(self):
        from aks.runtime import Compiler
        from aks.target import Target
        from test_sme_widened_operand import ordered_reference
        target, compiler = Target.host(), Compiler()
        rng = np.random.default_rng(319)
        lanes = target.sme_bits // 32
        for n, k in ((4 * lanes, 5 * lanes), (4 * lanes + 3, 5 * lanes), (5 * lanes + 1, 3 * lanes + 1)):
            a, w = operands(1, n, k)
            bias = input_tensor('bias', (n,))
            graph = Kernel('row_product', bias - (a @ w.T))
            left = rng.normal(size=a.shape).astype('f4')[:, ::-1]
            q = rng.integers(-128, 128, w.shape, dtype='i1')
            data = rng.normal(size=(n, 1)).astype('f4')[::-1]
            offsets = rng.normal(size=n).astype('f4')[::-1]
            for backend in ('c', 'llvm'):
                sched, _ = plan_source(graph, compiler, target, backend, None)
                self.assertEqual(sched.matrix_engine, 'sme')
                source, _, _ = compiler._source(graph, backend, sched, target)
                marker = 'llvm.aarch64.sve.fmla.nxv4f32' if backend == 'llvm' else 'fmla %0.s'
                indexed = 'llvm.aarch64.sve.fmla.lane.nxv4f32' if backend == 'llvm' else 'svmla_lane_f32'
                whole = n % (2 * lanes) == 0 and k % lanes == 0
                self.assertEqual(indexed in source, whole)
                self.assertEqual(marker in source, not whole and k % lanes == 0)
                exe = compiler.build(graph, backend=backend, schedule=sched).native(compiler)
                out = np.full(n + 2, -99, dtype='f4')
                work = np.empty(exe.workspace_bytes, 'u1')
                for view in (q, q[:, ::-1]):
                    exe.prepare(left=left, right=view, scale=data, bias=offsets,
                                outputs=(out[1:-1].reshape(1, n),), workspace=work)()
                    ref = offsets - ordered_reference(left, (view.astype('f4') * data).T)
                    np.testing.assert_array_equal(out[1:-1].view('u4'), ref[0].view('u4'))
                    np.testing.assert_array_equal(out[[0, -1]], [-99, -99])

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_exact_product_in_transposed_panel(self):
        from aks.target import Target
        lanes = Target.host().sme_bits // 32
        for rows, tail in ((1, 0), (1, 2), (3, 2), (lanes // 4, 3), (lanes // 2, 0)):
            with self.subTest(rows=rows, tail=tail):
                self._check_exact_panel(rows, tail)

    def _check_exact_panel(self, rows, tail):
        from aks.runtime import Compiler
        from aks.target import Target
        from test_sme_widened_operand import ordered_reference
        target = Target.host()
        compiler = Compiler()
        rng = np.random.default_rng(167)
        width = target.sme_bits // 16
        m, n, k = rows, width * 3 + tail, width * 5
        a = input_tensor('a', (m, k))
        b = input_tensor('b', (n, k // 2), 'u8')
        scale = input_tensor('scale', (n, 5), 'f16')
        offset = input_tensor('offset', (n, 5), 'f16')
        j = arange(k)
        codes = (b.cast('i32').take(j // 2, 1) >> (j % 2 * 4)) & 15
        rhs = codes.cast('f32') * scale.cast('f32').take(j // width, 1)
        rhs = rhs - offset.cast('f32').take(j // width, 1)
        graph = Kernel('ordered_blocks', a @ rhs.T)
        left = rng.normal(size=a.shape).astype('f4')[:, ::-1]
        data = rng.integers(0, 256, b.shape, dtype='u1')
        scales = rng.normal(size=scale.shape).astype('f2')[::-1]
        offsets = rng.normal(size=offset.shape).astype('f2')[:, ::-1]
        for backend in ('llvm', 'c'):
            sched, _ = plan_source(graph, compiler, target, backend, None)
            self.assertEqual(sched.matrix_engine, 'sme')
            source, _, _ = compiler._source(graph, backend, sched, target)
            self.assertIn('llvm.fma.nxv4f32' if backend == 'llvm' else 'fnmsb', source)
            quad = 'llvm.aarch64.sve.ld1rq.nxv4f32' if backend == 'llvm' else 'svld1rq_f32'
            self.assertEqual(quad in source, rows == 1 and not tail)
            exe = compiler.build(graph, backend=backend, schedule=sched).native(compiler)
            out = np.empty((m, n), 'f4')
            for view in (data, data[:, ::-1]):
                exe.prepare(a=left, b=view, scale=scales, offset=offsets, outputs=(out,),
                            workspace=np.empty(exe.workspace_bytes, 'u1'))()
                values = np.stack((view & 15, view >> 4), axis=-1).reshape(n, k).astype('f4')
                decoded = values * scales.repeat(width, axis=1) - offsets.repeat(width, axis=1)
                ref = ordered_reference(left, decoded.T)
                np.testing.assert_array_equal(out.view('u4'), ref.view('u4'))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_repeated_contiguous_slices_with_panel_tail_and_reversed_strides(self):
        from aks.runtime import Compiler
        from aks.target import Target
        from test_sme_widened_operand import ordered_reference
        rng = np.random.default_rng(629)
        compiler = Compiler()
        span = Target.host().sme_bits // 32
        k = 6 * span
        for m, n in ((1, 4 * span), (3, 4 * span + 5), (5, 6 * span)):
            a = input_tensor('x', (m, k))
            b = input_tensor('y', (n, k // 2), 'u8')
            j = arange(k)
            index = j // (span * 2) * span + j % span
            values = b.cast('i32').take(index, axis=1)
            shifts = ((j % (span * 2)) // span) * 4
            rhs = ((values >> shifts) & 15).cast('f32') - 8.0
            kernel = Kernel('slice_repeat', a @ rhs.T)
            left = rng.normal(size=a.shape).astype('f4')
            raw = rng.integers(0, 256, size=b.shape, dtype='u1')
            for backend in ('c', 'llvm'):
                schedule, stages = plan_source(kernel, compiler, Target.host(), backend, None)
                self.assertIsNone(stages)
                self.assertEqual(schedule.matrix_engine, 'sme')
                exe = compiler.build(kernel, backend=backend, schedule=schedule).native(compiler)
                out = np.empty(kernel.outputs[0].shape, 'f4')
                scratch = np.empty(exe.workspace_bytes, 'u1')
                padded = np.pad(raw, ((0, 0), (0, 3)))[:, :raw.shape[1]]
                for right in (raw, raw[:, ::-1], raw[::-1], padded):
                    exe.prepare(x=left, y=right, outputs=(out,), workspace=scratch)()
                    blocks = right.reshape(n, -1, span)
                    decoded = np.concatenate((blocks & 15, blocks >> 4), axis=2)
                    expected = ordered_reference(left, (decoded.reshape(n, k).astype('f4') - 8).T)
                    np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_multi_load_row_consumes_transposed_fragments_in_order(self):
        from aks.runtime import Compiler
        from aks.target import Target
        from test_sme_widened_operand import ordered_reference
        target, compiler = Target.host(), Compiler()
        rng = np.random.default_rng(178)
        period = 2 * (target.sme_bits // 32)
        k = 5 * period
        for n in (3 * period, 3 * period + 1):
            a = input_tensor('a', (1, k))
            b = input_tensor('b', (n, k), 'i8')
            s = input_tensor('s', (n, 5), 'f16')
            w = b.reshape(n, 5, period).cast('f32') * s.reshape(n, 5, 1).cast('f32')
            graph = Kernel('indexed_row', a @ w.reshape(n, k).T)
            x = rng.normal(size=a.shape).astype('f4')[:, ::-1]
            y = rng.integers(-128, 128, b.shape, dtype='i1')[::-1]
            scale = rng.normal(size=s.shape).astype('f2')[::-1, ::-1]
            for backend in ('llvm', 'c'):
                schedule, stages = plan_source(graph, compiler, target, backend, None)
                self.assertIsNone(stages)
                self.assertEqual(schedule.matrix_engine, 'sme')
                exe = compiler.build(graph, backend=backend, schedule=schedule)
                for data in (y, y[:, ::-1]):
                    out = np.empty((1, n), 'f4')
                    exe.prepare(a=x, b=data, s=scale, outputs=[out])()
                    weights = data.astype('f4') * scale.astype('f4').repeat(period, axis=1)
                    expected = ordered_reference(x, weights.T)
                    np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_grouped_broadcast_with_signed_strides_and_lane_periods(self):
        from aks.runtime import Compiler
        from aks.target import Target
        from test_sme_widened_operand import ordered_reference
        rng = np.random.default_rng(419)
        compiler = Compiler()
        full = 4 * (Target.host().sme_bits // 32)
        for period, dtype, lane_period, n in ((16, 'i8', 2, 53), (24, 'u8', 5, 53), (13, 'i8', 3, 53),
                                              (32, 'u8', 2, 53), (32, 'i8', 1, 53),
                                              (32, 'u8', 2, full), (32, 'i8', 1, full)):
            k = 3 * period
            a = input_tensor('a', (3, k))
            repeat = 2 if period == 32 and dtype == 'u8' else 1
            packed = input_tensor('packed', (n, k // repeat), dtype)
            scale = input_tensor('scale', (n, 3), 'f16')
            j = arange(k)
            expanded = scale.cast('f32').take(j // period, axis=1)
            codes = packed.cast('i32')
            if repeat > 1:
                codes = codes.take(j // repeat, axis=1)
            values_ir = (codes >> (j % lane_period)).cast('f32')
            if lane_period == 1:
                rhs = (packed.reshape(n, 3, period).cast('f32') * scale.cast('f32').reshape(n, 3, 1)).reshape(n, k)
            elif period == 24:
                rhs = (values_ir.reshape(n, 3, period) * scale.cast('f32').reshape(n, 3, 1)).reshape(n, k)
            else:
                rhs = values_ir * expanded
            graph = Kernel('grouped_broadcast', a @ rhs.T)
            left = rng.normal(size=a.shape).astype('f4')[:, ::-1]
            raw = rng.integers(0, 256, size=packed.shape, dtype='u1').view('i1' if dtype=='i8' else 'u1')[:, ::-1]
            scales = rng.normal(size=scale.shape).astype('f2')[::-1, ::-1]
            values = (raw.astype('i4').repeat(repeat, axis=1) >> (np.arange(k) % lane_period)).astype('f4')
            expected = ordered_reference(left, (values * scales.astype('f4').repeat(period, axis=1)).T)
            for backend in ('c', 'llvm'):
                forced = schedule_for(graph, Target.host())
                compiler._source(graph, backend, forced, Target.host())
                schedule, _ = plan_source(graph, compiler, Target.host(), backend, None)
                self.assertEqual(schedule.matrix_engine, 'sme')
                exe = compiler.build(graph, backend=backend, schedule=schedule).native(compiler)
                out = np.empty((3, n), 'f4')
                for data in (raw, raw.copy()):
                    exe.prepare(a=left, packed=data, scale=scales, outputs=(out,),
                                workspace=np.empty(exe.workspace_bytes, 'u1'))()
                    np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))

    def test_tall_projection_keeps_one_converted_rhs_and_one_row_panel(self):
        import llvmlite.binding as llvm
        for m in (93, 187):
            a, b = operands(m, 93, 39)
            bias = input_tensor('bias', (93,))
            graph = Kernel('tall_projection', bias - a @ b.T)
            target = replace(TARGET, sve_bits=256)
            for backend in ('c', 'llvm'):
                compiler = offline_compiler()
                sched, stages = plan_source(graph, compiler, target, backend, None, allow_host_queries=False)
                self.assertIsNone(stages)
                self.assertEqual(sched.matrix_engine, 'sme')
                source, _, metadata = compiler._source(graph, backend, sched, target)
                self.assertLessEqual(metadata['workspace_bytes'], 4 * ((93 + 16) * 39 + 93) + 3 * 63)
                if backend == 'llvm':
                    llvm.parse_assembly(source).verify()

    def test_column_expression_fuses_at_export_with_distinct_vector_lengths(self):
        a, b = operands(7, 83, 39)
        bias = input_tensor('bias', (83,))
        scale = input_tensor('gain', (1, 1))
        dot = a @ b.T
        graph = Kernel('post_ops', (bias - dot) * scale)
        target = replace(TARGET, sve_bits=256)
        for backend in ('c', 'llvm'):
            compiler = offline_compiler()
            sched, stages = plan_source(graph, compiler, target, backend, None, allow_host_queries=False)
            self.assertIsNone(stages)
            src, _, metadata = compiler._source(graph, backend, sched, target)
            self.assertIn('mopa', src)
            self.assertLess(metadata['workspace_bytes'], 4 * (39 * (7 + 32) + 128))
        self.assertIsNone(schedule_for(Kernel('other_coordinate', dot + dot[:, ::-1]), target))
        self.assertIsNone(schedule_for(Kernel('returned_product', (dot, dot + bias)), target))

    def test_bounded_workspace_across_output_widths_and_vector_lengths(self):
        compiler = offline_compiler()
        for vector_bits in (128, 512):
            target = replace(TARGET, sve_bits=vector_bits)
            for n in (83, 169):
                a, b = operands(7, n, 39)
                kernel = Kernel('converted', a @ b.T)
                for backend in ('c', 'llvm'):
                    schedule, stages = plan_source(kernel, compiler, target, backend, None,
                                                   allow_host_queries=False)
                    self.assertIsNone(stages)
                    self.assertEqual(schedule.matrix_engine, 'sme')
                    source, _, metadata = compiler._source(kernel, backend, schedule, target)
                    self.assertIn('mopa', source)
                    self.assertIn('scatter', source)
                    self.assertIn('svread_ver_za32_f32_m' if backend == 'c' else
                                  'llvm.aarch64.sme.read.vert.nxv4f32', source)
                    self.assertLessEqual(metadata['workspace_bytes'], 4 * (7 + 32) * 39 + 126)

    def test_thin_transposed_inputs_keep_right_fragments_in_za(self):
        a = input_tensor('a', (5, 67), 'f32')
        b = input_tensor('b', (139, 67), 'f32')
        graph = Kernel('thin_transpose', a @ b.T)
        for sve_bits, sme_bits in ((128, 256), (256, 512), (512, 512)):
            target = replace(TARGET, sve_bits=sve_bits, sme_bits=sme_bits)
            for backend, marker in (('c', 'svread_ver_za32_f32_m'),
                                    ('llvm', 'llvm.aarch64.sme.read.vert.nxv4f32')):
                compiler = offline_compiler()
                schedule, stages = plan_source(graph, compiler, target, backend, None,
                                               allow_host_queries=False)
                self.assertIsNone(stages)
                source, _, metadata = compiler._source(graph, backend, schedule, target)
                self.assertIn(marker, source)
                self.assertLess(metadata['workspace_bytes'], 4 * 139 * 67)
        self.assertIsNone(schedule_for(Kernel('more_rows', input_tensor('x', (33, 67)) @ b.T), TARGET))

    def test_full_width_inputs_and_observable_operands_remain_separate(self):
        a, b = operands(7, 83, 39)
        wide = input_tensor('wide', b.shape)
        self.assertIsNone(schedule_for(Kernel('visible', (a @ b.T, b)), TARGET))
        self.assertIsNone(schedule_for(Kernel('wide', a @ (b + wide).T), TARGET))
        self.assertIsNone(schedule_for(Kernel('strict_half', a @ b.cast('f16').cast('f32').T), TARGET))
        a, b = operands(63, 64, 39)
        self.assertIsNone(schedule_for(Kernel('little_reuse', a @ b.T), TARGET))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_kernel_rebinds_signed_strides_and_rebuilds_converted_weight(self):
        from aks.runtime import Compiler
        from aks.target import Target
        from test_sme_widened_operand import ordered_reference
        a, b = operands(7, 83, 39)
        bias = input_tensor('bias', (83,))
        g = Kernel('rebind_panel', bias - (a @ b.T))
        compiler = Compiler()
        rng = np.random.default_rng(328)
        left = rng.normal(size=a.shape).astype('f4')
        raw = rng.integers(-128, 128, size=b.shape, dtype='i1')[:, ::-1]
        scales = rng.normal(size=(83, 1)).astype('f4')[::-1]
        bias_values = rng.normal(size=83).astype('f4')[::-1]
        for backend in ('c', 'llvm'):
            schedule, _ = plan_source(g, compiler, Target.host(), backend, None)
            exe = compiler.build(g, backend=backend, schedule=schedule).native(compiler)
            out = np.empty((7, 83), 'f4')
            scratch = np.empty(exe.workspace_bytes, 'u1')
            call = exe.prepare(left=left, right=raw, scale=scales, bias=bias_values,
                               outputs=(out,), workspace=scratch)
            for _ in range(2):
                raw[:, 1::2] ^= np.int8(37)
                bias_values[::2] *= -1
                call()
                expected = bias_values - ordered_reference(left, (raw.astype('f4') * scales).T)
                np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))
