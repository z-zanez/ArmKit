from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel, Schedule, arange, input_tensor, select, while_loop
from aks.interpreter import interpret
from aks.loop_inactive import inactive_body, specialize


class InactiveTests(unittest.TestCase):
    def test_derived_presence_keeps_shared_ranges(self):
        q = input_tensor('state_0', (37, 16))
        active = input_tensor('state_1', (16,))
        p = input_tensor('state_2', (16,))
        level = arange(37).reshape(37, 1)
        wet = (q > 0) & (active > 0)
        low = select(wet, level, 37).min(0)
        high = select(wet, level, -1).max(0)
        present = (high >= low) & (active > 0)
        power = (q.abs() + 1) ** .7
        value = power / (power.sum(0, True, order='ordered') + 1)
        region = Kernel('presence', (select(present, value, q), present.cast('f32'),
            p + select(present, value.sum(0), 0)))
        rewritten = specialize(region)
        self.assertIsNot(rewritten, region)
        self.assertTrue(any(n.op in {'min', 'max'} and len(n.shape) == 1 for n in rewritten.semantic_nodes))
        for mode in ('dry', 'wet', 'mixed'):
            raw = -np.ones((37, 16), 'f4')
            if mode != 'dry':
                raw[:, :8 if mode == 'mixed' else 16] = .5
            inputs = dict(state_0=raw, state_1=np.ones(16, 'f4'), state_2=np.full(16, -0., 'f4'))
            for a, b in zip(interpret(region, inputs), interpret(rewritten, inputs)):
                np.testing.assert_array_equal(a.view('u4'), b.view('u4'))

    def test_inactive_transition_keeps_add_zero_and_counter(self):
        q = input_tensor('local_state_0', (37, 16))
        count = input_tensor('local_state_1', (16,), 'i32')
        p = input_tensor('local_state_2', (16,))
        mask = count > 0
        power = (q.abs() + 1) ** .7
        value = power / (power.sum(0, True, order='ordered') + 1)
        region = Kernel('inactive_semantics', (
            select(mask, value, q), p + select(mask, value.sum(0), 0), count - 1))
        cold = inactive_body(region, mask)
        self.assertTrue(any(n.op == 'add' and any(a.op == 'input' and
                            a.attr('name') == 'local_state_2' for a in n.args) for n in cold.nodes))
        self.assertFalse(any(n.op in {'pow', 'div'} for n in cold.nodes))
        rewritten = specialize(region)
        self.assertIsNot(rewritten, region)
        raw = np.linspace(-2, 2, 37 * 16, dtype='f4').reshape(37, 16)
        raw[:, ::3] = -0.
        precip = np.resize(np.array([-0., np.nan, np.inf, -np.inf, 1.e-40, 0.], 'f4'), 16)
        for mode in ('inactive', 'mixed', 'active'):
            counts = (np.zeros(16, 'i4') if mode == 'inactive' else
                      np.arange(16, dtype='i4') % 3 if mode == 'mixed' else np.ones(16, 'i4'))
            inputs = dict(local_state_0=raw, local_state_1=counts, local_state_2=precip)
            expected = interpret(region, inputs)
            actual = interpret(rewritten, inputs)
            for a, b in zip(actual, expected):
                np.testing.assert_array_equal(a.view('u4'), b.view('u4'))
            if mode == 'inactive':
                for a, b in zip(interpret(cold, {p.attr('name'):inputs[p.attr('name')] for p in cold.inputs}), expected):
                    np.testing.assert_array_equal(a.view('u4'), b.view('u4'))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm node')
class NativeInactiveTests(unittest.TestCase):
    def test_shared_exit_derived_gate_and_cold_state_updates(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'inactive')
        for width in (16, 33):
            q = input_tensor('q', (37, width))
            count = input_tensor('count', (width,), 'i32')
            p = input_tensor('p', (width,))
            level = arange(37).reshape(37, 1)
            def step(state, steps, precipitation):
                wet = (state > 0) & (steps > 0)
                low = select(wet, level, 37).min(0)
                high = select(wet, level, -1).max(0)
                present = (high >= low) & (steps > 0)
                power = (state.abs() + 1) ** .7
                value = power / (power.sum(0, True, order='ordered') + 1)
                return select(present, value, state), steps - 1, precipitation + select(present, value.sum(0), 0)
            kernel = Kernel('derived_gate', while_loop(lambda state, steps, precipitation: steps.max() > 0,
                (q, count, p), step))
            for backend in ('c', 'llvm'):
                schedule = replace(Schedule(**compiler.plan(kernel, backend=backend)['schedule']), output_layout='strided')
                current = compiler.build(kernel, backend=backend, schedule=schedule)
                with patch('aks.loop_inactive.specialize', side_effect=lambda region, **kwargs: region):
                    previous = compiler.build(kernel, backend=backend, schedule=schedule)
                self.assertNotEqual(current.metadata['library_sha256'], previous.metadata['library_sha256'])
                raw = np.full((37, width), -1., 'f4')
                raw[:, ::3] = -0.
                counts = np.zeros(width, 'i4')
                precip = np.resize(np.array([-0., 0., np.nan, np.inf, -np.inf, 1.e-40], 'f4'), width)
                outputs = [guarded_empty((*n.shape[:-1], n.shape[-1] * 2), n.dtype.numpy_name) for n in kernel.outputs]
                for out in outputs:
                    out.array.fill(12345)
                workspace = guarded_empty((current.workspace_bytes,), 'u1')
                call = current.prepare(q=raw[:, ::-1], count=counts, p=precip,
                    outputs=tuple(o.array[..., ::2] for o in outputs), workspace=workspace.array)
                for mode in ('zero', 'dry', 'mixed', 'special'):
                    counts[:] = 0 if mode == 'zero' else np.arange(width) % 4
                    if mode == 'mixed':
                        raw[::2, ::2] = .5
                    if mode == 'special':
                        raw.flat[::17] = np.nan
                    expected = previous(q=raw[:, ::-1], count=counts, p=precip)
                    old_raw, old_counts, old_precip = raw.copy(), counts.copy(), precip.copy()
                    for repeat in range(2):
                        for a, b in zip(call(), expected):
                            if a.dtype.kind == 'f':
                                np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
                                valid = ~np.isnan(a)
                                np.testing.assert_array_equal(a[valid].view('u4'), b[valid].view('u4'))
                            else:
                                np.testing.assert_array_equal(a, b)
                    for a, b in ((raw, old_raw), (counts, old_counts), (precip, old_precip)):
                        np.testing.assert_array_equal(a.view('u4'), b.view('u4'))
                    workspace.check()
                    for out in outputs:
                        out.check()
                        np.testing.assert_array_equal(out.array[..., 1::2], 12345)
