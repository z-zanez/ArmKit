from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, arange, input_tensor, select, while_loop
from aks.control_flow import regions
from aks.interpreter import interpret
from aks.loop_body_tiles import _bind
from aks.loop_inactive import implied_gate, necessary_gate, specialize


def body(height, width):
    q = input_tensor('state_0', (height, width))
    count = input_tensor('state_1', (width,), 'i32')
    p = input_tensor('state_2', (width,))
    level = arange(height).reshape(height, 1)
    active = count > 0
    wet = (q > 0) & active
    low = select(wet, level, height).min(0)
    high = select(wet, level, -1).max(0)
    present = (high >= low) & active
    power = (q.abs() + 1) ** .7
    value = power / (power.sum(0, True, order='ordered') + 1)
    return Kernel('gate_body', (select(present, value, q), select(present, count - 1, count - 2),
        p + select(present, value.sum(0), 0))), present, active


def graph(height, width):
    template, _, _ = body(height, width)
    q = input_tensor('q', (height, width))
    count = input_tensor('count', (width,), 'i32')
    p = input_tensor('p', (width,))
    def advance(state, remaining, precipitation):
        return _bind(template, dict(state_0=state, state_1=remaining, state_2=precipitation))
    return Kernel('inactive_gate_loop', while_loop(lambda state, remaining, precipitation: remaining.max() > 0,
        (q, count, p), advance))


class InactiveGateTests(unittest.TestCase):
    def test_loop_condition_implication(self):
        original, predicate, gate = body(41, 17)
        count = gate.args[0]
        known = Kernel('condition', count.max() > 0)
        self.assertTrue(implied_gate(gate, known))
        self.assertTrue(implied_gate(gate, Kernel('condition', (count.max() > 0) & (count.min() >= -4))))
        self.assertTrue(implied_gate(gate, Kernel('condition', gate.cast('i32').max() > 0)))
        self.assertFalse(implied_gate(gate, Kernel('condition', (count.max() > 0) | (count.min() >= -4))))
        self.assertFalse(implied_gate(gate, Kernel('condition', count.max() > -1)))
        cloned_count = input_tensor('state_1', (17,), 'i32')
        self.assertTrue(implied_gate(gate, Kernel('condition', cloned_count.max() > 0)))
        other_count = input_tensor('state_4', (17,), 'i32')
        self.assertFalse(implied_gate(gate, Kernel('condition', other_count.max() > 0)))
        self.assertFalse(implied_gate(gate, Kernel('condition', (cloned_count + 1).max() > 0)))
        with patch('aks.loop_inactive.necessary_gate', return_value=None):
            prior = specialize(original)
        self.assertEqual(specialize(original, condition=known).to_json(include_sources=False),
                         prior.to_json(include_sources=False))
        floating = input_tensor('state_3', (17,))
        threshold = input_tensor('threshold', ())
        self.assertTrue(implied_gate(floating > threshold,
            Kernel('condition', floating.max() > threshold)))

    def test_conjunct_proof_and_lazy_reductions(self):
        original, predicate, gate = body(41, 17)
        deps = Kernel('predicate', predicate).nodes
        self.assertEqual(necessary_gate(predicate, deps), gate)
        rewritten = specialize(original)
        # The only root reduction tests the cheap column mask. Row scans stay lazy.
        reductions = [n for n in rewritten.nodes if n.op in {'sum', 'min', 'max'}]
        self.assertEqual(len(reductions), 1)
        self.assertEqual(reductions[0].shape, ())
        outer = next(n for n in rewritten.nodes if n.op == 'conditional_result')
        warm, cold = (r for _, r in regions(outer))
        self.assertTrue(any(n.op in {'min', 'max'} and len(n.shape) == 1 for n in warm.nodes))
        self.assertFalse(any(n.op in {'sum', 'min', 'max', 'pow', 'div'} for n in cold.nodes))
        for active in (0, 1):
            raw = np.linspace(-1, 1, 41*17, dtype='f4').reshape(41, 17)
            values = dict(state_0=raw, state_1=np.full(17, active, 'i4'), state_2=np.full(17, -0., 'f4'))
            for a, b in zip(interpret(original, values), interpret(rewritten, values)):
                np.testing.assert_array_equal(a.view('u4'), b.view('u4'))

    def test_disjunction_and_expensive_gates_are_not_assumed(self):
        q = input_tensor('state_0', (41, 17))
        count = input_tensor('state_1', (17,), 'i32')
        reduced = q.max(0) > 0
        for predicate in (reduced | (count > 0), reduced & ((q.sum(0) + 1) > 0), reduced):
            self.assertIsNone(necessary_gate(predicate, Kernel('predicate', predicate).nodes))
        scalar = input_tensor('state_2', (), 'bool')
        predicate = reduced & scalar
        self.assertIsNone(necessary_gate(predicate, Kernel('predicate', predicate).nodes))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativeInactiveGateTests(unittest.TestCase):
    def test_global_iterations_cold_updates_and_replay(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'gates')
        for height, width in ((41, 17), (65, 33)):
            kernel = graph(height, width)
            for backend in ('c', 'llvm'):
                schedule = replace(Schedule(**compiler.plan(kernel, backend=backend)['schedule']), output_layout='strided')
                current = compiler.build(kernel, backend=backend, schedule=schedule)
                with patch('aks.loop_inactive.necessary_gate', return_value=None):
                    previous = Compiler(cache_dir=compiler.cache).build(kernel, backend=backend, schedule=schedule)
                self.assertNotEqual(current.metadata['library_sha256'], previous.metadata['library_sha256'])
                raw = np.linspace(-1, 1, height*width, dtype='f4').reshape(height, width)[:, ::-1]
                raw[:, ::5] = -0.
                counts = np.zeros(width, 'i4')
                p = np.resize(np.array([-0., 0., np.nan, np.inf, -np.inf, 1e-40], 'f4'), width)
                output = [guarded_empty((*n.shape[:-1], n.shape[-1]*2), n.dtype.numpy_name) for n in kernel.outputs]
                for g in output: g.array.fill(12345)
                scratch = guarded_empty((max(current.workspace_bytes, previous.workspace_bytes),), 'u1')
                views = tuple(g.array[..., ::2] for g in output)
                calls = [e.prepare(q=raw, count=counts, p=p, outputs=views, workspace=scratch.array)
                         for e in (previous, current)]
                for mode in ('empty', 'mixed', 'tail', 'full', 'special'):
                    counts[:] = np.arange(width) % 5
                    if mode == 'empty': counts[:] = 0
                    if mode == 'tail':
                        counts[:] = 0
                        counts[-1] = 4
                    if mode == 'full': counts[:] = 3
                    if mode == 'special': raw[::7, ::3] = np.nan
                    before = tuple(a.copy() for a in (raw, counts, p))
                    expected = tuple(a.copy() for a in calls[0]())
                    for _ in range(2):
                        for a, b in zip(calls[1](), expected):
                            if a.dtype.kind == 'f':
                                np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
                                valid = ~np.isnan(b)
                                np.testing.assert_array_equal(a[valid].view('u4'), b[valid].view('u4'))
                            else: np.testing.assert_array_equal(a, b)
                        for a, b in zip((raw, counts, p), before):
                            np.testing.assert_array_equal(a.view('u4'), b.view('u4'))
                        scratch.check()
                        for g in output:
                            g.check()
                            np.testing.assert_array_equal(g.array[..., 1::2], 12345)
