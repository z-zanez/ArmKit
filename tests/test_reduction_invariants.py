"""Broadcast retention across independent-lane reduction iterations."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, Target, input_tensor
from aks import sve_producer_reduction as reduction


def graph(shape=(9, 19), axis=0, operation='sum', storage='f32'):
    x = input_tensor('x', shape, storage)
    row_shape = tuple(1 if i == axis else size for i, size in enumerate(shape))
    a, b = (input_tensor(name, row_shape, storage) for name in ('a', 'b'))
    if storage != 'f32':
        x, a, b = (node.cast('f32') for node in (x, a, b))
    value = x * (a / b) + a
    total = (value.sum(axis, order='ordered') if operation == 'sum'
             else getattr(value, operation)(axis))
    return Kernel('reduction_invariants', (value, total))


class ReductionInvariantTests(unittest.TestCase):
    def test_shape_proof_and_short_loop(self):
        for shape, axis in (((9, 19), 0), ((3, 9, 19), 1), ((9, 3, 19), 0)):
            chosen = reduction.retained_invariants(reduction.plan(graph(shape, axis)))
            self.assertEqual(len(chosen), 2)
            self.assertTrue(all(node.shape[axis] == 1 for node in chosen))
        self.assertFalse(reduction.retained_invariants(reduction.plan(graph((7, 19)))))
        x = input_tensor('x', (9, 19))
        a = input_tensor('a', (9, 1))
        value = x * a
        self.assertFalse(reduction.retained_invariants(reduction.plan(
            Kernel('varying_rows', (value, value.sum(0, order='ordered'))))))

    def test_register_bound(self):
        x = input_tensor('x', (9, 19))
        value = x
        for i in range(8):
            value = value + input_tensor('w' + str(i), (1, 19)) * x
        kernel = Kernel('many_coefficients', (value, value.sum(0, order='ordered')))
        self.assertEqual(len(reduction.retained_invariants(reduction.plan(kernel))), 4)

    def test_division_is_outside_reduction(self):
        from aks.sve_affine_reads import AffineReadLowerer
        from test_sve_exp import instructions
        kernel = graph()
        lowerer = AffineReadLowerer(kernel, Schedule(matrix_engine='sve', tile=(1, 16, 1)),
            Target('aarch64-linux-gnu', features=('sve',), sve_bits=512))
        lowerer.contiguous_reads = True
        lowerer.read_axes = set()
        body = reduction.lower(lowerer, reduction.plan(kernel))
        loops = [i for i in instructions(body) if i.op == 'reduce']
        self.assertEqual(len(loops), 1)
        self.assertNotIn('arm_div', [i.op for i in instructions(loops[0].body)])
        self.assertIn('arm_div', [i.op for i in instructions(body)])


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativeReductionInvariantTests(unittest.TestCase):
    def test_axes_types_special_values_and_layouts(self):
        from aks.runtime import Compiler
        from test_output_layout import destination
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'invariants')
        cases = (((9, 19), 0, 'sum', 'f32'), ((3, 9, 19), 1, 'sum', 'f16'),
                 ((9, 3, 19), 0, 'min', 'f32'), ((3, 9, 19), 1, 'max', 'f32'))
        for shape, axis, operation, storage in cases:
            kernel = graph(shape, axis, operation, storage)
            rng = np.random.default_rng(29)
            values = {node.attr('name'): (rng.uniform(.5, 2., node.shape)).astype(
                'f2' if storage == 'f16' else 'f4') for node in kernel.inputs}
            if storage == 'f32':
                values['a'].reshape(-1)[:5] = [np.nan, np.inf, -np.inf, -0., 0.]
                if operation == 'sum':
                    for row, number in enumerate((1e20, 1., -1e20, 3., 4., -3., 1., 2., 3.)):
                        values['x'][row, 5:] = number
            for backend in ('c', 'llvm'):
                schedule = Schedule(**{**compiler.plan(kernel, backend=backend,
                    target=Target.host())['schedule'], 'output_layout': 'strided'})
                with patch.object(reduction, 'retained_invariants', return_value=()):
                    old = compiler.build(kernel, backend=backend, schedule=schedule)
                new = compiler.build(kernel, backend=backend, schedule=schedule)
                self.assertEqual(new.workspace_bytes, 0)
                for reverse in (False, True):
                    inputs = {n: v[..., ::-1] if reverse else v for n, v in values.items()}
                    before = {n: v.copy() for n, v in inputs.items()}
                    expected = old(**inputs)
                    for mode in ('plain', 'reverse', 'padded', 'transpose'):
                        allocations = [destination(v.shape, 'f4', mode) for v in expected]
                        call = new.prepare(**inputs, outputs=[v[1] for v in allocations])
                        for _ in range(2):
                            call()
                            for (owner, got, touched), want in zip(allocations, expected):
                                np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
                                finite = ~np.isnan(want)
                                np.testing.assert_array_equal(got[finite].view('u4'), want[finite].view('u4'))
                                np.testing.assert_array_equal(owner[~touched], 93)
                            for name, value in inputs.items():
                                np.testing.assert_array_equal(value.view('u2' if storage == 'f16' else 'u4'),
                                    before[name].view('u2' if storage == 'f16' else 'u4'))


if __name__ == '__main__':
    unittest.main()
