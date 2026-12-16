"""Automatic bounded expansion for affine division and square root."""
import os
from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor, select
from aks.affine_vector_width import select_schedule


def graph(shape, kind):
    x = input_tensor('x', (*shape[:-1], shape[-1]+1))
    a, b = x[..., 1:], x[..., :-1]
    if kind == 'division':
        result = (a-b)/(a*a+b*b+1.)
    elif kind == 'sqrt':
        result = (a*a+b*b+1.).sqrt()
    else:
        y = input_tensor('y', x.shape)
        c, d = y[..., 1:], y[..., :-1]
        shared = (a-b)*(c+d)
        if kind == 'paired_sqrt':
            first = (shared*shared+a*a+1.).sqrt()
            second = (shared*shared+b*b+1.).sqrt()
        else:
            first = (shared+a)/(c*c+1.)
            second = (shared-b)/(d*d+1.)
        result = (select(first > 0, first, 0.), select(second < 1, second, 1.))
    return Kernel('latency_neighborhood', result)


class LatencyVectorWidthTests(unittest.TestCase):
    def test_vector_relative_bounds_and_strict_math(self):
        for bits in (128, 384, 512, 1024, 2048):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            lanes = bits//32
            for kind in ('paired', 'paired_sqrt'):
                selected = select_schedule(graph((64, 2*lanes-1), kind), target)
                self.assertIsNotNone(selected)
                self.assertEqual(selected.tile, (1, 2*lanes, 1))
                self.assertEqual(selected.math_mode, 'strict')
                for columns in (lanes, 4*lanes+1):
                    self.assertIsNone(select_schedule(graph((64, columns), kind), target))

    def test_single_output_math_retains_preceding_policy(self):
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        for kind in ('division', 'sqrt'):
            for shape in ((7, 19), (64, 31), (3, 19, 31), (64, 129)):
                self.assertIsNone(select_schedule(graph(shape, kind), target))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm worker')
class NativeLatencyVectorWidthTests(unittest.TestCase):
    def test_special_values_strides_and_guarded_outputs(self):
        from aks.runtime import Compiler
        from test_output_layout import destination
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'latency-width')
        special = np.array([0., -0., 1., -1., np.inf, -np.inf, np.nan, 1.e-38, -1.e-38], 'f4')
        for kind in ('paired', 'paired_sqrt'):
            kernel = graph((3, 19, 31), kind)
            raw = {n.attr('name'): np.resize(special, np.prod(n.shape)).reshape(n.shape)
                   for n in kernel.inputs}
            for backend in ('c', 'llvm'):
                plan = compiler.plan(kernel, backend=backend, target=Target.host())
                self.assertEqual(plan['schedule']['tile'][1], 2*(Target.host().sve_bits//32))
                selected = replace(Schedule(**plan['schedule']), output_layout='strided')
                old = compiler.build(kernel, backend=backend,
                    schedule=replace(selected, tile=(1, Target.host().sve_bits//32, 1)))
                new = compiler.build(kernel, backend=backend, schedule=selected)
                self.assertEqual(new.workspace_bytes, 0)
                for layout in ('plain', 'reverse', 'padded'):
                    inputs = {name: value if layout == 'plain' else value[..., ::-1]
                              if layout == 'reverse' else np.ascontiguousarray(value.T).T
                              for name, value in raw.items()}
                    before = {name: value.view('u4').copy() for name, value in inputs.items()}
                    wanted = [np.empty(n.shape, 'f4') for n in kernel.outputs]
                    destinations = [destination(n.shape, 'f4', layout) for n in kernel.outputs]
                    prior = old.prepare(**inputs, outputs=wanted)
                    call = new.prepare(**inputs, outputs=[d[1] for d in destinations])
                    for _ in range(2):
                        prior(); call()
                        for (storage, actual, touched), expected in zip(destinations, wanted):
                            np.testing.assert_array_equal(actual.view('u4'), expected.view('u4'))
                            np.testing.assert_array_equal(storage[~touched], 93)
                        for name, value in inputs.items():
                            np.testing.assert_array_equal(value.view('u4'), before[name])
