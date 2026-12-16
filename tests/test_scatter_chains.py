"""Unobserved private scatter intermediates can donate storage, including conflicts."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, arange, constant_table, for_loop, gather, input_tensor, scatter
from aks import scatter_updates


def graph(kind='plain', reduction='replace', length=33):
    x = input_tensor('x', (length,))
    values = input_tensor('values', (8,))
    first = scatter(x, arange(8), values)
    indices = constant_table((1, 1, -1, length, 4, 5, 5, 7), dtype='i32')
    payload = values + 1
    if kind == 'dependent':
        payload = gather(first, arange(8)) + 1
    second = scatter(first, indices, payload, mask=arange(8) < 7, reduction=reduction)
    third = scatter(second, arange(8) + length - 8, values - 1)
    outputs = (third, first) if kind == 'observed' else (third,)
    if kind == 'view':
        outputs = (third, first.reshape(3, 11))
    return Kernel('scatter_chain', outputs)


class ScatterChainTests(unittest.TestCase):
    def test_observers_and_update_dependencies(self):
        for kind, expected in (('plain', 2), ('observed', 1), ('dependent', 1), ('view', 1)):
            kernel = graph(kind)
            self.assertEqual(len(scatter_updates.chain_candidates(kernel.nodes, kernel.outputs)), expected)

    def test_nonlocal_base_is_not_owned(self):
        kernel = graph()
        scatters = [n for n in kernel.nodes if n.op == 'scatter']
        self.assertFalse(scatter_updates.chain_candidates((scatters[1],), (scatters[1],)))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires allocated Arm worker')
    def test_native_conflicts_observers_and_replay(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'scatter-chains'
        compiler = Compiler(cache_dir=root / 'cache')
        schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1), workspace_reuse=True)
        for backend in ('c', 'llvm'):
            for kind, reduction in (('plain', 'replace'), ('plain', 'add'), ('plain', 'min'),
                                    ('plain', 'max'), ('observed', 'replace'),
                                    ('dependent', 'replace'), ('view', 'replace')):
                kernel = graph(kind, reduction)
                with patch.object(scatter_updates, 'donate_chain', return_value=None):
                    original = compiler.build(kernel, backend=backend, schedule=schedule)
                selected = []
                implementation = scatter_updates.donate_chain
                def record(driver, node):
                    value = implementation(driver, node)
                    if value is not None:
                        selected.append(value)
                    return value
                with patch.object(scatter_updates, 'donate_chain', record):
                    optimized = compiler.build(kernel, backend=backend, schedule=schedule)
                self.assertTrue(selected)
                self.assertLessEqual(optimized.workspace_bytes, original.workspace_bytes)
                x = guarded_copy(np.linspace(-2, 2, 33, dtype='f4'))
                v = guarded_copy(np.array([0., -0., 2., -3., 4., 1., 3., -2.], 'f4'))
                for replay in range(2):
                    before = x.array.copy()
                    expected = original(x=x.array, values=v.array)
                    outputs = [guarded_empty(n.shape, 'f4') for n in kernel.outputs]
                    scratch = guarded_empty((optimized.workspace_bytes,), 'u1')
                    scratch.array.fill(0xa5)
                    actual = optimized.prepare(x=x.array, values=v.array,
                        outputs=tuple(g.array for g in outputs), workspace=scratch.array)()
                    for a, b in zip(actual, expected):
                        np.testing.assert_array_equal(a.view('u4'), b.view('u4'))
                    for a, b in zip(actual, kernel.interpret(x=x.array, values=v.array)):
                        np.testing.assert_array_equal(a, b)
                    np.testing.assert_array_equal(x.array.view('u4'), before.view('u4'))
                    for guard in (*outputs, scratch, x, v):
                        guard.check()
                    x.array[:] += .25

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires allocated Arm worker')
    def test_native_loop_snapshot(self):
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'scatter-chain-loop'
        x = input_tensor('x', (33,))
        count = input_tensor('count', (), 'i32')
        def body(i, state, previous):
            first = scatter(state, arange(8), gather(state, arange(8)) + 1)
            return scatter(first, arange(8) + 8, gather(state, arange(8)) - 1), state
        kernel = Kernel('chain_loop', for_loop(count, (x, x + 1), body))
        compiler = Compiler(cache_dir=root)
        for backend in ('c', 'llvm'):
            exe = compiler.build(kernel, backend=backend)
            inputs = {'x': np.linspace(-1, 1, 33, dtype='f4'), 'count': np.array(0, 'i4')}
            for steps in (0, 1, 4):
                inputs['count'][...] = steps
                for a, b in zip(exe(**inputs), kernel.interpret(**inputs)):
                    np.testing.assert_array_equal(a.view('u4'), b.view('u4'))


if __name__ == '__main__':
    unittest.main()
