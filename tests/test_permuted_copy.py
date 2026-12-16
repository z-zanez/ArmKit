import os
import unittest

import numpy as np

from aks import Kernel, Schedule, input_tensor, jit
from aks.arm import lower_sve
from aks.vector_phases import walk
from test_auto_schedule import TARGET


class PermutedCopyTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'LX2 worker required')
    def test_private_panel_pitch_and_replay(self):
        from aks import CpuTopology, plan_composition
        from aks.compiler_pipeline import plan_source
        from aks.composition_storage import default_scratch
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        rng = np.random.default_rng(121)
        with NativePool(1, cpus=CpuTopology.host().select(1), compiler=compiler) as pool:
            lanes = pool.target.sme_bits // 32
            width, fields = lanes // 2, lanes + 9
            for bands in (2*lanes, 2*lanes + 1):
                x = input_tensor('x', (bands, width, fields))
                a = input_tensor('a', (lanes+5, fields*3))
                b = x.window(1, 3, padding=1).transpose(2, 3, 0, 1).reshape(fields*3, -1)
                graph = Kernel('panel_product', a @ b)
                for backend in ('llvm', 'c'):
                    options = dict(compiler=compiler, target=pool.target, backend=backend, workers=1)
                    _, plan = plan_source(graph, schedule=None, **options)
                    i, = plan.intermediate_ids
                    pitch = bands * width * 4
                    _, grid = plan_source(graph, schedule=None, task_grid=True, **options)
                    self.assertEqual(grid.intermediate_view(i, 0).strides, (pitch, 4))
                    expected = pitch + (64 if bands == 2 * lanes else 0)
                    self.assertEqual(plan.intermediate_view(i, 0).strides, (expected, 4))
                    self.assertGreaterEqual(plan.intermediate_layout[1], (fields*3-1)*expected + pitch)
                    tiles = tuple(s.schedule.tile for s in plan.stages)
                    replay = default_scratch(plan_composition(graph, _recorded_tiles=tiles, **options))
                    self.assertEqual(replay.intermediate_layout, plan.intermediate_layout)
                    self.assertEqual(replay.intermediate_view(i, 0), plan.intermediate_view(i, 0))
                    public = plan_composition(Kernel('published', (b, a @ b)), **options)
                    self.assertFalse(set(public.output_ids).intersection(public.intermediate_ids))
                    exe = replay.build(compiler, pool=pool)
                    values = rng.integers(-4, 5, x.shape).astype('f4')[:, ::-1]
                    weights = rng.integers(-4, 5, a.shape).astype('f4')
                    buf = np.full(exe.workspace_bytes + 128, 173, dtype='u1')
                    call = exe.prepare(x=values, a=weights, workspace=buf[64:-64])
                    for _ in range(2):
                        padded = np.pad(values, ((0, 0), (1, 1), (0, 0)))
                        runs = np.stack([padded[:, j:j+width] for j in range(3)], axis=-1)
                        rhs = runs.transpose(2, 3, 0, 1).reshape(b.shape)
                        np.testing.assert_array_equal(call()[0], weights @ rhs)
                        np.testing.assert_array_equal(buf[:64], 173)
                        np.testing.assert_array_equal(buf[-64:], 173)
                        values[0] *= -1

    def test_forwarded_coordinates(self):
        from aks.compiler_pipeline import plan_source
        from aks.sve_matvec import permuted_schedule
        from test_auto_schedule import offline_compiler
        fields, taps = 7, 5
        m = 4 * (TARGET.sve_bits // 32)
        x = input_tensor('x', (1, fields))
        right = x.window(0, taps, padding=2).transpose(1, 2, 0).reshape(fields*taps, 1)
        def graph(rows, rhs):
            w = input_tensor('w', (taps, fields, rows))
            return Kernel('forward', w.transpose(2, 1, 0).reshape(rows, fields*taps) @ rhs)
        for backend in ('c', 'llvm'):
            kernel = graph(m, right)
            schedule, staged = plan_source(kernel, offline_compiler(), TARGET, backend, None)
            self.assertIsNone(staged)
            self.assertEqual(schedule.matrix_engine, 'sve')
        self.assertIsNone(permuted_schedule(graph(m+1, right), TARGET))
        wrong = x.window(0, taps, padding=2).transpose(2, 1, 0).reshape(fields*taps, 1)
        self.assertIsNone(permuted_schedule(graph(m, wrong), TARGET))

    @unittest.skipUnless(os.environ.get('AKS_CC'), 'native compiler required')
    def test_forwarded_native(self):
        from aks.runtime import Compiler
        from aks.target import Target
        from aks.compiler_pipeline import plan_source
        from test_sme_widened_operand import ordered_reference
        compiler, target = Compiler(), Target.host()
        rng = np.random.default_rng(472)
        m = target.sve_bits // 32 + 3
        x = input_tensor('x', (1, 1, 5))
        a = input_tensor('a', (3, 2, 5, m))
        right = x.window(0, 3, padding=(2, 2), dilation=2).window(1, 2, padding=(1, 0))
        b = right.transpose(2, 3, 4, 0, 1).reshape(30, 1)
        left = a.transpose(3, 2, 0, 1).reshape(m, 30)
        kernel = Kernel('padded', (left @ b).reshape(m, 1, 1).transpose(1, 2, 0))
        inp = rng.normal(size=x.shape).astype('f4')[:, :, ::-1]
        weight = rng.normal(size=a.shape).astype('f4')[:, :, :, ::-1]
        padded = np.zeros((5, 3, 2), dtype='f4')
        padded[:, 1, 1] = inp[0, 0]
        ref = ordered_reference(weight.transpose(3, 2, 0, 1).reshape(m, 30), padded.reshape(30, 1))
        for backend in ('c', 'llvm'):
            schedule, composition = plan_source(kernel, compiler, target, backend, None)
            self.assertIsNone(composition)
            exe = compiler.build(kernel, backend=backend, schedule=schedule)
            self.assertEqual(exe.workspace_bytes, 0)
            dest = np.empty(m, 'f4')
            exe.prepare(a=weight, x=inp, outputs=[dest.reshape(1, 1, m)])()
            np.testing.assert_array_equal(dest.view('u4'), ref[:, 0].view('u4'))

    def test_window_layout_guard_and_replay(self):
        from aks import plan_composition
        from aks.window_input import transpose_schedule
        from test_auto_schedule import offline_compiler
        lanes = TARGET.sme_bits // 32
        for width, fields in ((lanes, lanes), (2*lanes, lanes+1), (2*lanes, 2*lanes)):
            x = input_tensor('x', (2, width, fields))
            view = x.window(1, 3, padding=1).transpose(2, 3, 0, 1)
            runs = view.reshape(fields*3, 2*width)
            candidate = transpose_schedule(Kernel('runs', runs), TARGET)
            if width <= lanes or fields % lanes:
                self.assertIsNone(candidate)
                continue
            self.assertIsNotNone(candidate)
            a = input_tensor('a', (2*lanes, fields*3))
            for backend in ('llvm', 'c'):
                options = dict(compiler=offline_compiler(), target=TARGET, backend=backend)
                graph = Kernel('field_project', a @ runs)
                plan = plan_composition(graph, **options)
                schedules = tuple(s.schedule for s in plan.stages)
                self.assertEqual(len(schedules), 1)
                self.assertEqual(plan.intermediate_ids, ())
                self.assertEqual(schedules[0].matrix_engine, 'sme')
                replay = plan_composition(graph, _recorded_tiles=tuple(s.tile for s in schedules), **options)
                self.assertEqual(schedules, tuple(s.schedule for s in replay.stages))
                public = plan_composition(Kernel('published', (runs, a @ runs)), **options)
                self.assertNotIn(candidate, [s.schedule for s in public.stages])
                self.assertEqual(len(public.output_ids), 2)
                # A second consumer that needs the original matrix keeps
                # the intermediate, including the standalone transpose.
                shared = plan_composition(Kernel('shared', (runs + 1, a @ runs)), **options)
                self.assertIn(candidate, [s.schedule for s in shared.stages])

    @unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'LX2 worker required')
    def test_shifted_rhs_panels(self):
        from aks.runtime import Compiler
        from aks.target import Target
        from test_sme_widened_operand import ordered_reference
        from aks.compiler_pipeline import plan_source
        target, compiler = Target.host(), Compiler()
        lanes = target.sme_bits // 32
        rng = np.random.default_rng(21)
        for width in (lanes // 2, lanes + 3, 2 * lanes):
            x = input_tensor('x', (3, width, lanes))
            a = input_tensor('a', (2 * lanes + 1, lanes * 4))
            runs = x.window(1, 4, padding=(1, 5), dilation=2).transpose(2, 3, 0, 1)
            kernel = Kernel('shifted', a @ runs.reshape(lanes * 4, -1))
            values = rng.normal(size=x.shape).astype('f4')
            weights = rng.normal(size=a.shape).astype('f4')
            for backend in ('c', 'llvm'):
                schedule, plan = plan_source(kernel, compiler, target, backend, None)
                self.assertIsNone(plan)
                self.assertEqual(schedule.matrix_engine, 'sme')
                exe = compiler.build(kernel, backend=backend, schedule=schedule)
                buf = np.full(exe.workspace_bytes + 128, 183, dtype='u1')
                dest = np.empty(kernel.outputs[0].shape, dtype='f4')
                for src in (values, values[::-1, ::-1], values[:, :, ::-1]):
                    call = exe.prepare(x=src, a=weights, outputs=(dest,), workspace=buf[64:-64])
                    for _ in range(2):
                        padded = np.pad(src, ((0, 0), (1, 5), (0, 0)))
                        rhs = np.lib.stride_tricks.sliding_window_view(padded, 7, axis=1)[..., ::2]
                        ref = ordered_reference(weights, rhs.transpose(2, 3, 0, 1).reshape(lanes * 4, -1))
                        call()
                        np.testing.assert_array_equal(dest.view('u4'), ref.view('u4'))
                        np.testing.assert_array_equal(buf[:64], 183)
                        np.testing.assert_array_equal(buf[-64:], 183)
                        src[0, 0, 0] += 1

    @unittest.skipUnless(os.environ.get('AKS_CC'), 'native compiler required')
    def test_field_transpose_windows(self):
        from aks.runtime import Compiler
        from aks.target import Target
        from aks.window_input import transpose_schedule
        target, compiler = Target.host(), Compiler()
        lanes = target.sme_bits // 32
        for w, step, taps in ((lanes, 1, 3), (2*lanes+3, 2, 4)):
            x = input_tensor('x', (2, w, 2*lanes))
            v = x.window(1, taps, padding=(1, 6), dilation=step)
            out = v.transpose(2, 3, 0, 1).reshape(2*lanes*taps, -1)
            graph = Kernel('field_runs', out)
            schedule = transpose_schedule(graph, target)
            self.assertIsNotNone(schedule)
            data = np.arange(np.prod(x.shape), dtype='f4').reshape(x.shape)
            for backend in ('llvm', 'c'):
                exe = compiler.build(graph, backend=backend, schedule=schedule)
                for src in (data, data[::-1, ::-1], data[:, :, ::-1]):
                    padded = np.pad(src, ((0, 0), (1, 6), (0, 0)))
                    expected = np.lib.stride_tricks.sliding_window_view(
                        padded, (taps-1)*step+1, axis=1)[..., ::step]
                    dest = np.empty(out.shape, dtype='f4')
                    exe.prepare(x=src, outputs=[dest])()
                    np.testing.assert_array_equal(dest, expected.transpose(2, 3, 0, 1).reshape(out.shape))

    def test_column_grid_replays_final_tile(self):
        from aks import plan_composition
        from test_auto_schedule import offline_compiler
        a = input_tensor('a', (6, 9, 47))
        b = input_tensor('b', (54, 77))
        matrix = a.transpose(2, 1, 0).reshape(47, 54)
        graph = Kernel('column_replay', (matrix @ b).reshape(47, 7, 11).transpose(1, 2, 0))
        compiler = offline_compiler()
        for backend in ('llvm', 'c'):
            options = dict(compiler=compiler, target=TARGET, backend=backend)
            first = plan_composition(graph, **options)
            tiles = tuple(s.schedule.tile for s in first.stages)
            again = plan_composition(graph, _recorded_tiles=tiles, **options)
            def signature(plan):
                return tuple((s.kernel.to_json(), s.schedule, s.inputs, s.outputs) for s in plan.stages)
            self.assertEqual(signature(first), signature(again))
            self.assertEqual(first.compilation_estimate, again.compilation_estimate)
            self.assertEqual(first.stages[-1].schedule.tile_order, 'column-major')

    def test_layout_propagated_only_for_private_left_inputs(self):
        from aks import plan_composition
        from aks.composition_storage import default_scratch
        from test_auto_schedule import offline_compiler
        x = input_tensor('x', (5, 7, 19))
        w = x.transpose(2, 1, 0).reshape(19, 35)
        y = input_tensor('y', (35, 11))
        for outputs, expected in (((w @ y,), True), ((w, w @ y), False),
                                  ((y.T @ w.T,), False)):
            graph = Kernel('private_operand', outputs)
            # Streaming packing retains a separate producer for this layout.
            schedule = Schedule(matrix_engine='sme', tile=(16, 32, 32), output_layout='strided',
                                streaming_packing=True, za_pack=True)
            plan = plan_composition(graph, compiler=offline_compiler(), target=TARGET,
                                    matrix_schedule=schedule)
            self.assertFalse(default_scratch(plan).column_major)
            self.assertFalse(default_scratch(plan, cache_bytes=128).column_major)
            layout = default_scratch(plan, cache_bytes=1 << 18)
            self.assertEqual(bool(layout.column_major), expected)
            if expected:
                self.assertEqual(layout.intermediate_view(layout.column_major[0], 0).strides, (4, 76))

    def test_permuted_column_default_and_replay(self):
        from aks import plan_composition
        from aks.sve_matvec import permuted_schedule
        from test_auto_schedule import offline_compiler
        a = input_tensor('a', (5, 2, 7, 41))
        b = input_tensor('b', (70, 1))
        left = a.transpose(3, 2, 0, 1).reshape(41, 70)
        out = (left @ b).reshape(41, 1, 1).transpose(1, 2, 0)
        graph = Kernel('single_use_rows', out)
        for backend in ('llvm', 'c'):
            opts = dict(compiler=offline_compiler(), target=TARGET, backend=backend)
            plan = plan_composition(graph, **opts)
            schedules = tuple(s.schedule for s in plan.stages)
            self.assertEqual(schedules[-1].matrix_engine, 'sve')
            replay = plan_composition(graph, _recorded_tiles=tuple(s.tile for s in schedules), **opts)
            self.assertEqual(schedules, tuple(s.schedule for s in replay.stages))
        multi = Kernel('multi_column', left @ input_tensor('rhs', (70, 2)))
        self.assertIsNone(permuted_schedule(multi, TARGET))

    @unittest.skipUnless(os.environ.get('AKS_CC'), 'native compiler required')
    def test_permuted_column_native(self):
        from aks.runtime import Compiler
        from aks.target import Target
        from test_sme_widened_operand import ordered_reference
        compiler = Compiler()
        target = Target.host()
        lanes = target.sve_bits // 32
        rng = np.random.default_rng(361)
        for m in (lanes+3, 5*lanes):
            a = input_tensor('a', (3, 5, 7, m))
            b = input_tensor('b', (105, 1))
            dot = a.transpose(3, 2, 0, 1).reshape(m, 105) @ b
            x = rng.normal(size=a.shape).astype('f4')
            y = rng.normal(size=b.shape).astype('f4')[::-1]
            for out in (dot, dot.reshape(m, 1, 1).transpose(1, 2, 0)):
                kernel = Kernel('permuted_column', out)
                schedule = Schedule(matrix_engine='sve', tile=(1, lanes*4, 1), output_layout='strided')
                self.assertEqual(lower_sve(kernel, schedule, target).workspace_bytes, 0)
                for backend in ('c', 'llvm'):
                    exe = compiler.build(kernel, backend=backend, schedule=schedule)
                    for src in (x, x[:, ::-1, :, ::-1]):
                        ref = ordered_reference(src.transpose(3, 2, 0, 1).reshape(m, 105), y)
                        dest = np.empty(2*m, 'f4')[::-2].reshape(out.shape)
                        exe.prepare(a=src, b=y, outputs=[dest])()
                        np.testing.assert_array_equal(dest.view('u4'), ref.reshape(out.shape).view('u4'))

    def test_permuted_rows_consumed_by_packing(self):
        from aks import plan_composition
        from test_auto_schedule import offline_compiler
        x = input_tensor('x', (5, 7, 19))
        w = x.transpose(2, 1, 0).reshape(19, 35)
        y = input_tensor('y', (35, 11))
        for backend in ('c', 'llvm'):
            compiler = offline_compiler()
            for outputs, count in (((w @ y,), 1), ((w, w @ y), 2)):
                graph = Kernel('permuted_operands', outputs)
                plan = plan_composition(graph, compiler=compiler, target=TARGET, backend=backend)
                self.assertEqual(len(plan.stages), count)

    @unittest.skipUnless(os.environ.get('AKS_CC'), 'native compiler required')
    def test_permuted_rows_native(self):
        from aks.runtime import Compiler
        from aks.target import Target
        from test_sme_widened_operand import ordered_reference
        compiler = Compiler()
        lanes = Target.host().sme_bits // 32
        rng = np.random.default_rng(359)
        for m in (lanes + 1, 2 * lanes):
            a = input_tensor('a', (3, 5, 7, m))
            b = input_tensor('b', (105, lanes + 3))
            kernel = Kernel('ordered_panel', a.transpose(3, 2, 0, 1).reshape(m, 105) @ b)
            x = rng.normal(size=a.shape).astype('f4')
            y = rng.normal(size=b.shape).astype('f4')
            schedule = Schedule(matrix_engine='sme', tile=(lanes, 2*lanes, 32))
            for backend in ('c', 'llvm'):
                exe = compiler.build(kernel, backend=backend, schedule=schedule)
                out = np.empty(kernel.outputs[0].shape, 'f4')
                for v in (x, x[:, ::-1, :, ::-1], x[::-1]):
                    exe.prepare(a=v, b=y, outputs=(out,))()
                    ref = ordered_reference(v.transpose(3, 2, 0, 1).reshape(m, 105), y)
                    np.testing.assert_array_equal(out.view('u4'), ref.view('u4'))

    def test_linear_output_requires_order_and_whole_vectors(self):
        from aks.sme_column_output import linear_epilogue
        a = input_tensor('a', (7, 13))
        b = input_tensor('b', (13, 80))
        bias = input_tensor('bias', (7,))
        result = a @ b + bias.reshape(7, 1)
        aligned = result.reshape(7, 1, 5, 16)
        def match(out, layout='strided'):
            return linear_epilogue(Kernel('out', out), 16, layout)
        self.assertIsNotNone(match(aligned.transpose(1, 0, 2, 3)))
        self.assertIsNone(match(aligned.transpose(1, 2, 0, 3)))
        self.assertIsNone(match(result.reshape(7, 16, 5)))
        self.assertIsNotNone(match(result.reshape(7, 16, 5), 'contiguous'))
        self.assertIsNone(match((a @ input_tensor('x', (13, 40))).reshape(7, 5, 8)))

    @unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'LX2 worker required')
    def test_linear_output_native(self):
        from aks.runtime import Compiler
        from aks.target import Target
        from aks.arm import lower_sme
        from test_sme_widened_operand import ordered_reference
        compiler, target = Compiler(), Target.host()
        lanes = target.sme_bits // 32
        rng = np.random.default_rng(338)
        for layout, width in (('contiguous', lanes + 3), ('strided', lanes)):
            m, k = lanes - 3, lanes + 1
            left = input_tensor('a', (m, k))
            right = input_tensor('b', (k, 3 * width))
            bias = input_tensor('bias', (m,))
            out = (left @ right + bias.reshape(m, 1)).reshape(m, 1, 3, width).transpose(1, 0, 2, 3)
            graph = Kernel('linear_result', out)
            schedule = Schedule(matrix_engine='sme', tile=(lanes, 2*lanes, 32), output_layout=layout)
            lower_sme(graph, schedule, target)
            for backend in ('c', 'llvm'):
                exe = compiler.build(graph, backend=backend, schedule=schedule)
                a = rng.normal(size=left.shape).astype('f4')[:, ::-1]
                b = rng.normal(size=right.shape).astype('f4')[::-1]
                c = rng.normal(size=m).astype('f4')[::-1]
                guard = np.full((1, m, 3, 2*width), -3, dtype='f4')
                dest = guard[..., ::-2] if layout == 'strided' else np.empty(out.shape, dtype='f4')
                call = exe.prepare(a=a, b=b, bias=c, outputs=[dest])
                for _ in range(2):
                    call()
                    reference = (ordered_reference(a, b) + c[:, None]).reshape(out.shape)
                    np.testing.assert_array_equal(dest.view('u4'), reference.view('u4'))
                    np.testing.assert_array_equal(guard[..., ::2], -3)
                    c[:] *= -1

    def test_column_export_requires_linear_position_order(self):
        from aks.sme_column_output import transposed_product
        a = input_tensor('a', (19, 21))
        b = input_tensor('b', (21, 35))
        product = a @ b
        view = product.reshape(19, 5, 7)
        self.assertIs(transposed_product(product.T), product)
        self.assertIs(transposed_product(view.transpose(1, 2, 0)), product)
        self.assertIsNone(transposed_product(view.transpose(2, 1, 0)))
        self.assertIsNone(transposed_product(product.reshape(5, 7, 19).T))

    @unittest.skipUnless(os.environ.get('AKS_CC'), 'native compiler required')
    def test_split_column_export_native(self):
        from aks.runtime import Compiler
        from aks.target import Target
        from aks.arm import lower_sme
        from test_sme_widened_operand import ordered_reference
        compiler = Compiler()
        target = Target.host()
        lanes = target.sme_bits // 32
        rng = np.random.default_rng(535)
        for m, cols in ((lanes + 1, (2, lanes + 3)), (lanes, (1, 2, lanes))):
            left = input_tensor('a', (m, 39))
            right = input_tensor('b', (39, int(np.prod(cols))))
            out = (left @ right).reshape(m, *cols).transpose(*range(1, len(cols)+1), 0)
            graph = Kernel('column_result', out)
            a = rng.normal(size=left.shape).astype('f4')[:, ::-1]
            b = rng.normal(size=right.shape).astype('f4')[::-1]
            reference = ordered_reference(a, b).T.reshape(*cols, m)
            for layout in ('strided', 'contiguous'):
                schedule = Schedule(matrix_engine='sme', tile=(lanes, 2*lanes, 32), output_layout=layout)
                ir = lower_sme(graph, schedule, target)
                self.assertIn('arm_za_read_vertical_f32', {i.op for i in walk(ir.body)})
                for backend in ('c', 'llvm'):
                    exe = compiler.build(graph, backend=backend, schedule=schedule)
                    guard = np.full((*cols, 2*m), -3, dtype='f4')
                    destinations = [np.empty(out.shape, dtype='f4')]
                    if layout == 'strided':
                        destinations.extend((guard[..., ::-2], guard[..., :m]))
                    for dest in destinations:
                        exe.prepare(a=a, b=b, outputs=[dest])()
                        np.testing.assert_array_equal(dest.view('u4'), reference.view('u4'))
                        if dest.strides[-1] < 0:
                            np.testing.assert_array_equal(guard[..., ::2], -3)

    @unittest.skipUnless(os.environ.get('AKS_CC'), 'native compiler required')
    def test_shifted_interleaved_rows(self):
        from aks.runtime import Compiler
        from aks.target import Target
        target = Target.host()
        lanes = target.sve_bits // 32
        compiler = Compiler()
        schedule = Schedule(matrix_engine='sve', tile=(1, lanes, 1), output_layout='strided')
        for width, taps, dilation, stride in ((7, 3, 1, 1), (lanes-4, 3, 1, 1),
                                              (lanes-3, 3, 1, 1), (35, 5, 2, 1), (39, 3, 1, 2)):
            if width <= 0:
                continue
            x = input_tensor('x', (2, width, lanes + 1))
            padding = (2, dilation * (taps - 1))
            v = x.window(1, taps, padding=padding, stride=stride, dilation=dilation)
            y = v.transpose(2, 3, 0, 1).reshape((lanes + 1)*taps, -1)
            graph = Kernel('overlapping_rows', y)
            program = lower_sve(graph, schedule, target)
            shifts = any(i.op == 'arm_ext_f32' for i in walk(program.body))
            self.assertEqual(shifts, stride == 1 and (taps-1)*dilation < lanes)
            data = np.arange(np.prod(x.shape), dtype='f4').reshape(x.shape)
            for backend in ('c', 'llvm'):
                exe = compiler.build(graph, backend=backend, schedule=schedule)
                for src in (data, data[::-1, ::-1, ::-1], np.broadcast_to(data[:, :1], x.shape)):
                    p = np.pad(src, ((0, 0), padding, (0, 0)))
                    expected = np.stack([p[:, j*dilation:j*dilation+width+2:stride]
                                         for j in range(taps)], axis=-1)
                    guard = np.full((y.shape[0], y.shape[1]*2), -1, dtype='f4')
                    dest = guard[:, ::-2]
                    exe.prepare(x=src, outputs=[dest])()
                    np.testing.assert_array_equal(dest, expected.transpose(2, 3, 0, 1).reshape(y.shape))
                    np.testing.assert_array_equal(guard[:, ::2], -1)

    @unittest.skipUnless(os.environ.get('AKS_CC'), 'native compiler required')
    def test_overlapping_window_axes(self):
        from aks.runtime import Compiler
        from aks.target import Target
        target, compiler = Target.host(), Compiler()
        lanes = target.sve_bits // 32
        schedule = Schedule(matrix_engine='sve', tile=(1, lanes, 1), output_layout='strided')
        for h, width, span, step in ((6, 7, 3, 1), (11, 2*lanes+1, 2, 2)):
            x = input_tensor('x', (2, h, width, lanes+1))
            v = x.window(1, span, stride=step, dilation=step, padding=(2, 1)).window(2, 3, padding=1)
            out = v.transpose(3, 4, 5, 0, 1, 2).reshape((lanes+1)*span*3, -1)
            graph = Kernel('overlapping_axes', out)
            data = np.arange(np.prod(x.shape), dtype='f4').reshape(x.shape)
            for backend in ('c', 'llvm'):
                exe = compiler.build(graph, backend=backend, schedule=schedule)
                for src in (data, data[::-1, ::-1, ::-1, ::-1]):
                    padded = np.pad(src, ((0, 0), (2, 1), (1, 1), (0, 0)))
                    view = np.lib.stride_tricks.sliding_window_view(
                        padded, ((span-1)*step+1, 3), axis=(1, 2))[:, ::step, :, :, ::step, :]
                    expected = view.transpose(3, 4, 5, 0, 1, 2).reshape(out.shape)
                    guard = np.full((out.shape[0], 2*out.shape[1]), -1, dtype='f4')
                    for dest in (np.empty(out.shape, dtype='f4'), guard[:, ::-2]):
                        exe.prepare(x=src, outputs=[dest])()
                        np.testing.assert_array_equal(dest, expected)
                        np.testing.assert_array_equal(guard[:, ::2], -1)

    @unittest.skipUnless(os.environ.get('AKS_CC'), 'native compiler required')
    def test_interleaved_window_bands(self):
        from pathlib import Path
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'bands')
        schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1), output_layout='strided')
        x = input_tensor('x', (4, 39, 19))
        w = x.window(1, 3, stride=2, dilation=2, padding=(2, 1))
        y = w.transpose(2, 3, 0, 1).reshape(57, 76)
        graph = Kernel('bands', y)
        for backend in ('c', 'llvm'):
            exe = compiler.build(graph, backend=backend, schedule=schedule)
            data = np.arange(4 * 39 * 19, dtype='f4').reshape(x.shape)
            for v in (data, data[::-1, ::-1, ::-1]):
                padded = np.pad(v, ((0, 0), (2, 1), (0, 0)))
                expect = np.stack([padded[:, t:t+38:2, :] for t in (0, 2, 4)], axis=-1)
                guard = np.full((57, 152), -7, dtype='f4')
                dest = guard[:, ::-2]
                call = exe.prepare(x=v, outputs=[dest])
                call()
                np.testing.assert_array_equal(dest, expect.transpose(2, 3, 0, 1).reshape(y.shape))
                np.testing.assert_array_equal(guard[:, ::2], -7)

    @unittest.skipUnless(os.environ.get('AKS_CC'), 'native compiler required')
    def test_preserved_axis_and_output_stride(self):
        from pathlib import Path
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'axis')
        schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1), output_layout='strided')
        for dtype, storage in (('i32', 'i4'), ('f32', 'f4')):
            x = input_tensor('x', (2, 7, 5, 29), dtype)
            y = x.transpose(1, 3, 0, 2).reshape(7, 29, 10)
            graph = Kernel('permuted', y)
            for backend in ('c', 'llvm'):
                exe = compiler.build(graph, backend=backend, schedule=schedule)
                self.assertEqual(exe.workspace_bytes, 0)
                a = np.arange(2030, dtype=storage).reshape(x.shape)
                for v in (a, a[:, ::-1, :, ::-1]):
                    guard = np.full((7, 58, 10), -3, dtype=storage)
                    dest = guard[:, ::-2, :]
                    call = exe.prepare(x=v, outputs=[dest])
                    call()
                    np.testing.assert_array_equal(dest, v.transpose(1, 3, 0, 2).reshape(y.shape))
                    np.testing.assert_array_equal(guard[:, ::2, :], -3)

    def test_axis_and_layout(self):
        def ops(width, layout):
            x = input_tensor('x', (2, 7, 5, width))
            y = x.transpose(1, 3, 0, 2).reshape(7, width * 10)
            s = Schedule(matrix_engine='sve', tile=(1, 16, 1), output_layout=layout)
            p = lower_sve(Kernel('projection', y), s, TARGET)
            return {i.op for i in walk(p.body)}
        self.assertIn('arm_output_scatter_store', ops(29, 'contiguous'))
        self.assertNotIn('arm_lane_predicate', ops(29, 'contiguous'))
        self.assertNotIn('arm_output_scatter_store', ops(3, 'contiguous'))
        self.assertIn('arm_lane_predicate', ops(29, 'strided'))

    @unittest.skipUnless(os.environ.get('AKS_CC'), 'native compiler required')
    def test_strides_and_partial_vectors(self):
        for backend in ('c', 'llvm'):
            @jit(backend=backend)
            def project(x):
                return x.transpose(1, 3, 0, 2).reshape(7, 290)

            with project:
                for dtype in ('f4', 'i4'):
                    x = np.arange(2 * 7 * 5 * 29, dtype=dtype).reshape(2, 7, 5, 29)
                    for v in (x, x[::-1, :, :, ::-1], np.broadcast_to(x[..., :1], x.shape),
                              np.repeat(x, 2, axis=-1)[..., ::2]):
                        expected = v.transpose(1, 3, 0, 2).reshape(7, 290)
                        np.testing.assert_array_equal(project(v), expected)
