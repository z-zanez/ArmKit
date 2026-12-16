"""Invariant FP32 layouts across owner-local source-grid recurrences."""
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Buffer, CpuTopology, FunctionBundle, constant_table, input_tensor, jit, load_block, program_id, store_block
from aks.grid_shared_launch import compile_shared_grid
from aks.grid_shared_packing import SharedLowerer, lower
from aks.pool import NativePool
from aks.region_sme import RegionSMELowerer
from aks.runtime import Compiler
from aks.testing import guarded_copy, guarded_empty
from aks.vector_phases import walk
from aks.lowering import Instruction, Value


def recurrence(x: Buffer, weights: Buffer, output: Buffer, steps, side):
    group, first = program_id(1), program_id(0) * 16
    width = x.shape[2]
    fixed = load_block(x, (group, first, 0), (1, 16, width)).reshape(16, width)
    if side == 'right':
        state = constant_table((0.0,)).broadcast_to((width, 16))
    else:
        state = fixed
    for step in range(steps):
        weight = load_block(weights, (group, step, 0, 0), (1, 1, width, width)).reshape(width, width)
        if side == 'left':
            product = fixed @ weight
        elif side == 'right':
            product = weight @ fixed.T
        else:
            product = state @ weight
        state = product + state * .125
    if side == 'right':
        store_block(output, (group, 0, first), state.reshape(1, width, 16))
    else:
        store_block(output, (group, first, 0), state.reshape(1, 16, width))


@contextmanager
def previous_lowering():
    with patch.object(SharedLowerer, 'loop_invariants', RegionSMELowerer.loop_invariants), \
         patch.object(SharedLowerer, 'copy_to_materialized', RegionSMELowerer.copy_to_materialized):
        yield


class LayoutEffectTests(unittest.TestCase):
    def test_only_previously_completed_effects_allow_copy_reuse(self):
        operand = input_tensor('operand', (3, 5))
        destination = input_tensor('snapshot', (5, 3))
        source = SimpleNamespace(op='after', args=(object(), operand.T), shape=(5, 3))
        for completed in (False, True):
            for domain in ((), (1,)):
                driver = object.__new__(SharedLowerer)
                driver.domain_axes = domain
                driver.packing_once = frozenset((destination,))
                driver.packing_first = Value('first', 'bool')
                driver.effect_ready = completed
                driver.completed_capture_effect = lambda token: driver.effect_ready
                body = [Instruction('copy_effect_test')]

                def emit_copy(instance, source, destination):
                    instance.effect_ready = True
                    return body

                with patch.object(RegionSMELowerer, 'copy_to_materialized', emit_copy):
                    result = driver.copy_to_materialized(source, destination)
                if completed and domain:
                    self.assertEqual(result[0].op, 'if')
                    self.assertEqual(result[0].args, (driver.packing_first,))
                    self.assertIs(result[0].body, body)
                else:
                    self.assertIs(result, body)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class SharedInvariantLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'shared-invariant-layouts'
        cls.root.mkdir(parents=True, exist_ok=True)
        cls.compiler = Compiler(cache_dir=cls.root/'cache')
        cls.pool = NativePool(4, cpus=CpuTopology.host().select(4, policy='single-numa'), compiler=cls.compiler)

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()

    def test_layouts_tails_fresh_inputs_and_bundle(self):
        rng = np.random.default_rng(311031)
        for backend in ('c', 'llvm'):
            for side in ('left', 'right', 'changing'):
                with self.subTest(backend=backend, side=side), ExitStack() as stack:
                    x = guarded_copy(rng.normal(0, .15, (32, 139, 31)).astype('f4'))
                    weights = guarded_copy(rng.normal(0, .05, (32, 4, 31, 31)).astype('f4'))
                    shape = (32, 31, 139) if side == 'right' else (32, 139, 31)
                    out = guarded_empty(shape, 'f4')
                    args = (x.array, weights.array, out.array, 4, side)
                    fn = stack.enter_context(jit(recurrence, compiler=self.compiler, pool=self.pool, backend=backend))
                    ordinary = replace(fn[(9, 32)].compile(*args), _shared=None)
                    with previous_lowering():
                        prior_plan = lower(ordinary.kernel, ordinary.core.schedule, self.pool.target,
                                           ordinary.grid, domain_workers=4)
                        prior = compile_shared_grid(ordinary, _plan=prior_plan)
                    selected = []
                    original = SharedLowerer.copy_to_materialized

                    def observe(driver, source, destination):
                        result = original(driver, source, destination)
                        if ((result and result[0].op == 'if' and result[0].attrs.get('invariant_packing'))
                                or (destination in driver.packing_once and len(destination.shape) == 2)):
                            selected.append(driver.packing_first)
                        return result

                    with patch.object(SharedLowerer, 'copy_to_materialized', observe):
                        plan = lower(ordinary.kernel, ordinary.core.schedule, self.pool.target,
                                     ordinary.grid, domain_workers=4)
                    self.assertEqual(plan.domain_axes, (1,))
                    self.assertEqual(bool(selected), side != 'changing', (backend, side, selected))
                    for first in selected:
                        self.assertIsNotNone(first)
                        self.assertTrue(any(ins.op == 'if' and ins.args == (first,) and ins.body
                                            for ins in walk(plan.computation.body)))
                    compiled = compile_shared_grid(ordinary, _plan=plan)
                    scratch = guarded_empty(compiled.workspace_bytes + 8, 'u1')
                    baseline = stack.enter_context(prior.prepare(*args))
                    call = stack.enter_context(compiled.prepare(*args, workspace=scratch.array[8:]))
                    for replay in range(2):
                        baseline()
                        expected = out.array.copy()
                        out.array.fill(np.nan)
                        scratch.array[8:].fill(0xa5)
                        call()
                        np.testing.assert_array_equal(out.array.view('u4'), expected.view('u4'))
                        fixed = x.array.astype('f8')
                        if side == 'right':
                            fixed = fixed.swapaxes(1, 2)
                        reference = np.zeros_like(fixed) if side == 'right' else fixed.copy()
                        for step in range(4):
                            operand = reference if side == 'changing' else fixed
                            weight = weights.array[:, step].astype('f8')
                            product = weight @ operand if side == 'right' else operand @ weight
                            reference = product + reference * .125
                        np.testing.assert_allclose(out.array, reference, rtol=2e-4, atol=2e-6)
                        if replay == 0:
                            x.array[...] = rng.normal(0, .1, x.array.shape)
                            weights.array[...] = rng.normal(0, .04, weights.array.shape)
                    bundle_root = Path(tempfile.mkdtemp(prefix=f'{backend}-{side}-', dir=self.root))
                    path = compiled.export(bundle_root/'bundle')
                    with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('bundle compiled code')):
                        loaded = stack.enter_context(FunctionBundle(path).load(pool=self.pool))
                        out.array.fill(np.nan)
                        loaded(*args)
                        np.testing.assert_array_equal(out.array.view('u4'), expected.view('u4'))
                    for guard in (x, weights, out, scratch):
                        guard.check()


if __name__ == '__main__':
    unittest.main()
