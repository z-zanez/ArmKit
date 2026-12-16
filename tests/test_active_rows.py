import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, arange, for_loop, gather, input_tensor, select
from aks.active_rows import envelope, plan, retained_columns


class RowEnvelopeTests(unittest.TestCase):
    def test_retention_rejects_aliases_and_partial_storage(self):
        x = input_tensor('x', (36, 33))
        col = input_tensor('col', (33,))
        destination = input_tensor('out', (36, 33))
        source = x + col
        driver = SimpleNamespace(materialized={x: (0, 'f32'), col: (8192, 'f32'),
            destination: (16384, 'f32')}, workspace_rotations={},
            filling_materialized=set(), row_cache_values={})
        self.assertEqual(retained_columns(driver, source, destination), (col,))
        driver.materialized[x] = driver.materialized[destination]
        self.assertFalse(retained_columns(driver, source, destination))
        driver.materialized[x] = (0, 'f32')
        phase = object()
        driver.workspace_rotations = {0: (16384, phase), 16384: (0, phase)}
        self.assertEqual(retained_columns(driver, source, destination), (col,))
        driver.workspace_rotations[0] = (16384, object())
        self.assertFalse(retained_columns(driver, source, destination))
        driver.workspace_rotations = {}
        driver.filling_materialized.add(col)
        self.assertFalse(retained_columns(driver, source, destination))
        driver.filling_materialized.clear()
        driver.row_cache_values[col] = (0, True)
        self.assertFalse(retained_columns(driver, source, destination))

    def test_retention_register_budget(self):
        x = input_tensor('x', (36, 33))
        destination = input_tensor('out', x.shape)
        cols = [input_tensor('c' + str(i), (33,)) for i in range(5)]
        driver = SimpleNamespace(materialized={x: (0, 'f32'), destination: (8192, 'f32'),
            **{c: (16384 + 256*i, 'f32') for i, c in enumerate(cols)}},
            workspace_rotations={}, filling_materialized=set(), row_cache_values={})
        value = x
        for col in cols[:4]:
            value = value + col
        self.assertEqual(len(retained_columns(driver, value, destination)), 4)
        self.assertFalse(retained_columns(driver, value + cols[4], destination))

    def test_rows_are_not_square_column_coordinates(self):
        bound = input_tensor('bound', (16,), 'i32')
        private = {bound: (0, 'i32')}
        self.assertIsNotNone(envelope(arange(16).reshape(16, 1) >= bound, 16, 16, private))
        self.assertIsNone(envelope(arange(16).broadcast_to((16, 16)) >= bound, 16, 16, private))

    def test_unknown_disjunction_and_float_limits_are_not_proofs(self):
        bound = input_tensor('bound', (17,), 'i32')
        data = input_tensor('data', (8, 17))
        row = arange(8).reshape(8, 1)
        private = {bound: (0, 'i32'), data: (128, 'f32')}
        test = row >= bound
        self.assertIsNotNone(envelope(test & (data > 0), 8, 17, private))
        self.assertIsNone(envelope(test | (data > 0), 8, 17, private))
        self.assertIsNone(envelope(row.cast('f32') < bound.cast('f32'), 8, 17, private))


def recurrence(height, width, nested, cross_column=False):
    x = input_tensor('x', (height, width))
    rho = input_tensor('rho', (height, width))
    low, high = (input_tensor(name, (width,), 'i32') for name in ('low', 'high'))
    steps = input_tensor('steps', (), 'i32')

    def body(i, state, density, lo, hi):
        row, col = arange(height).reshape(height, 1), arange(width)
        position = (row + 1) * width + col - int(cross_column)
        mask = (row < height - 1) & (col > 0) if cross_column else row < height - 1
        other = gather(state.reshape(height * width), position, mask=mask)
        inside = (row >= lo) & (row <= hi)
        changed = state + ((other - state) / density) / density.sqrt()
        fallback = select(row.eq(lo - 1), state + other / density / density, state) if nested else state
        return select(inside, changed, fallback)

    return Kernel('row_bounded_recurrence', for_loop(steps, x, body, captures=(rho, low, high)))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativeRowEnvelopeTests(unittest.TestCase):
    def test_cross_column_reads_preserve_snapshot(self):
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'row-neighbors')
        kernel = recurrence(36, 33, True, cross_column=True)
        arrays = dict(x=np.linspace(-.2, 1., 36*33, dtype='f4').reshape(36,33),
                      rho=np.full((36,33),2.,'f4'), low=np.arange(33,dtype='i4') % 7,
                      high=np.full(33,32,'i4'), steps=np.array(3,'i4'))
        for backend in ('c', 'llvm'):
            schedule = Schedule(**compiler.plan(kernel, backend=backend)['schedule'])
            with patch('aks.active_rows.lower', return_value=None):
                old = compiler.build(kernel, backend=backend, schedule=schedule)
            new = compiler.build(kernel, backend=backend, schedule=schedule)
            call = new.prepare(**arrays)
            for count in (0,1,3,2):
                arrays['steps'][...] = count
                np.testing.assert_array_equal(call()[0].view('u4'), old(**arrays)[0].view('u4'))

    def test_masks_limits_replay_and_partial_rows(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'row-envelopes')
        changed = 0
        for height, width in ((8, 17), (16, 16), (36, 33), (65, 65)):
            for nested in (False, True):
                kernel = recurrence(height, width, nested)
                for backend in ('c', 'llvm'):
                    schedule = Schedule(**compiler.plan(kernel, backend=backend)['schedule'])
                    with patch('aks.active_rows.lower', return_value=None):
                        old = compiler.build(kernel, backend=backend, schedule=schedule)
                    new = compiler.build(kernel, backend=backend, schedule=schedule)
                    changed += old.metadata['library_sha256'] != new.metadata['library_sha256']
                    owners = dict(x=guarded_copy(np.linspace(-.5, 1, height * width, dtype='f4').reshape(height, width)[:, ::-1]),
                        rho=guarded_copy(np.full((height, width), 2., 'f4')),
                        low=guarded_copy(np.zeros(width, 'i4')),
                        high=guarded_copy(np.zeros(width, 'i4')), steps=guarded_copy(np.array(0, 'i4')))
                    inputs = {name: owner.array for name, owner in owners.items()}
                    output = guarded_empty((height, width), 'f4')
                    workspace = guarded_empty((new.workspace_bytes,), 'u1')
                    call = new.prepare(**inputs, outputs=(output.array,), workspace=workspace.array)
                    for lo, hi in ((2, 4), (0, height - 1), (height, height + 1), (-4, -1), (6, 1),
                                   (-2**31, 2**31 - 1), (2**31 - 1, -2**31)):
                        inputs['low'].fill(lo)
                        inputs['high'].fill(hi)
                        for count in (0, 1, 3, 2):
                            inputs['steps'][...] = count
                            wanted = old(**inputs)[0]
                            call()
                            np.testing.assert_array_equal(output.array.view('u4'), wanted.view('u4'))
                            for owner in (*owners.values(), output, workspace):
                                owner.check()
                    inputs['low'][:] = np.arange(width, dtype='i4') % height
                    inputs['high'][:] = height - 2
                    inputs['x'].flat[:5] = [0., -0., np.inf, -np.inf, np.nan]
                    wanted = old(**inputs)[0]
                    call()
                    np.testing.assert_array_equal(np.isnan(output.array), np.isnan(wanted))
                    valid = ~np.isnan(wanted)
                    np.testing.assert_array_equal(output.array[valid].view('u4'), wanted[valid].view('u4'))
        self.assertGreater(changed, 0)
