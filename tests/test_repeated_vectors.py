from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel, Schedule, input_tensor, select, while_loop
from aks.repeated_vectors import candidates


def graph(height, width, *, iterative=False):
    x = input_tensor('x', (height, width))
    b = input_tensor('b', (width,))
    c = input_tensor('c', (width,))
    def update(value, scale, offset):
        stat = value.min(0)
        factor = ((stat + scale) * (stat - scale) + scale * offset) / (stat.abs() + 1)
        return value * .125 + factor * .125, factor
    if iterative:
        steps = input_tensor('steps', (), 'i32')
        result = while_loop(lambda value, step, scale, offset: step > 0, (x, steps),
            lambda value, step, scale, offset: (update(value, scale, offset)[0], step - 1), captures=(b, c))
    else:
        result = update(x, b, c)
    return Kernel('repeated_statistics', result)


class RepeatedVectorTests(unittest.TestCase):
    def test_expensive_broadcast_within_a_reduction(self):
        x = input_tensor('x', (3, 37, 19))
        y = input_tensor('y', (3, 19))
        for factor, expected in ((y.tanh(), True), (y + 2, False)):
            row = factor.reshape(3, 1, 19)
            kernel = Kernel('broadcast_reduction', (x * row).sum(2))
            retained = candidates(kernel.nodes, {}, 16)
            self.assertEqual(row in retained, expected)
        # A full producer snapshot would exceed this reduction's output.
        narrow = input_tensor('narrow', (3, 4, 19))
        row = y.exp().reshape(3, 1, 19)
        self.assertFalse(candidates(Kernel('narrow', (narrow * row).sum(2)).nodes, {}, 16))

    def test_implicit_broadcast_and_partial_demand(self):
        kernel = graph(37, 19)
        selected = candidates(kernel.nodes, {}, 16)
        self.assertTrue(selected)
        self.assertTrue(all(n.shape == (19,) for n in selected))
        matrix = input_tensor('matrix', (37, 19))
        x = input_tensor('x', (19,))
        cheap = Kernel('cheap', matrix + x * 2)
        self.assertFalse(candidates(cheap.nodes, {}, 16))
        scalar = ((x + 1) * (x - 1) + x * 3) / (x.abs() + 1)
        partial = Kernel('partial', (matrix + scalar, scalar[::2]))
        self.assertFalse(candidates(partial.nodes, {}, 16))
        small = graph(1, 19)
        self.assertFalse(candidates(small.nodes, {}, 16))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm node')
class NativeRepeatedVectorTests(unittest.TestCase):
    def test_broadcast_factor_replays_with_fresh_inputs(self):
        from aks import repeated_vectors
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'broadcast-factor')
        x, y = input_tensor('x', (2, 41, 19)), input_tensor('y', (2, 19))
        graph = Kernel('weighted', (x * y.exp().reshape(2, 1, 19)).sum(2))
        random = np.random.default_rng(19)
        data = random.normal(size=x.shape).astype('f4')[:, :, ::-1]
        scores = random.normal(size=y.shape).astype('f4')[:, ::-1]
        for backend in ('c', 'llvm'):
            schedule = Schedule(**compiler.plan(graph, backend=backend)['schedule'])
            new = compiler.build(graph, backend=backend, schedule=schedule).native(compiler)
            with patch.object(repeated_vectors, 'candidates', return_value=frozenset()):
                old = compiler.build(graph, backend=backend, schedule=schedule).native(compiler)
            call = new.prepare(x=data, y=scores)
            for factor in (1.0, -0.5):
                scores *= factor
                expected, = old(x=data, y=scores)
                actual, = call()
                np.testing.assert_array_equal(actual.view('u4'), expected.view('u4'))

    def test_regions_layouts_replay_and_guards(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'statistics')
        for height, width, iterative in ((19, 17, False), (37, 33, True), (13, 65, True)):
            kernel = graph(height, width, iterative=iterative)
            for backend in ('c', 'llvm'):
                schedule = replace(Schedule(**compiler.plan(kernel, backend=backend)['schedule']), output_layout='strided')
                after = compiler.build(kernel, backend=backend, schedule=schedule)
                with patch('aks.repeated_vectors.candidates', return_value=frozenset()):
                    before = compiler.build(kernel, backend=backend, schedule=schedule)
                if width <= 64:
                    self.assertNotEqual(after.metadata['library_sha256'], before.metadata['library_sha256'])
                else:
                    self.assertEqual(after.metadata['library_sha256'], before.metadata['library_sha256'])
                raw = np.linspace(-1, 1, height * width, dtype='f4').reshape(height, width)
                inputs = dict(x=raw[:, ::-1], b=np.linspace(.25, .75, width, dtype='f4'),
                              c=np.linspace(.5, 1, width, dtype='f4'))
                if iterative:
                    inputs['steps'] = np.array(3, 'i4')
                scratch = guarded_empty((after.workspace_bytes,), 'u1')
                outputs = [guarded_empty((*n.shape[:-1], n.shape[-1] * 2), n.dtype.numpy_name)
                           if n.shape else guarded_empty((), n.dtype.numpy_name) for n in kernel.outputs]
                for out in outputs:
                    out.array.fill(12345)
                call = after.prepare(**inputs, outputs=tuple(o.array[..., ::2] if o.array.ndim else o.array
                    for o in outputs), workspace=scratch.array)
                for mode in ('normal', 'special', 'zero', 'replay'):
                    if mode == 'special':
                        raw.flat[::17] = np.nan
                        raw[:, ::7] = -0.
                        inputs['b'][::5] = np.inf
                    if mode == 'zero' and iterative:
                        inputs['steps'][...] = 0
                    if mode == 'replay':
                        raw.fill(.5)
                        inputs['b'].fill(.25)
                        if iterative:
                            inputs['steps'][...] = 2
                    old_inputs = {name: value.copy() for name, value in inputs.items()}
                    expected = before(**inputs)
                    for a, b in zip(call(), expected):
                        if a.dtype.kind == 'f':
                            np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
                            valid = ~np.isnan(a)
                            np.testing.assert_array_equal(a[valid].view('u4'), b[valid].view('u4'))
                        else:
                            np.testing.assert_array_equal(a, b)
                    for name, value in inputs.items():
                        np.testing.assert_array_equal(value.view('u4'), old_inputs[name].view('u4'))
                    scratch.check()
                    for out in outputs:
                        out.check()
                        if out.array.ndim:
                            np.testing.assert_array_equal(out.array[..., 1::2], 12345)
