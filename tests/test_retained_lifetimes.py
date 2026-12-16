from contextlib import contextmanager
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.sve_reduction import SVEReductionLowerer
from aks.sve_row_cache import cached_row_nodes, expression_nodes, row_cache_storage
from aks.sve_row_schedule import row_reduction_groups
from test_sve_axis_reduction import TARGET, SCHEDULE
from test_sve_row_fusion import exact_equal


def fixture(shape=(3, 257), direct_use=False):
    x = input_tensor('x', shape)
    a = x.exp()
    b = (a/(a.sum(-1, True)+1)).tanh()
    c = (x+b.sum(-1, True)).exp()
    output = b+c/(c.sum(-1, True)+1)
    if direct_use:
        output = output+a
    return Kernel('retained_lifetimes', output), (a, b, c)


def syntactic_storage(lowerer, nodes, *, enabled=None):
    from aks.sve_row_cache import preferred_cached_rows
    separate = tuple(range(len(nodes)))
    if enabled is None:
        enabled = preferred_cached_rows(lowerer, nodes)
    if not enabled or len(nodes) < 2:
        return separate
    regions = [expression_nodes(tuple(n.args[0] for n in group))
               for group in row_reduction_groups(lowerer)]
    regions.extend(expression_nodes((n,)) for n in lowerer.kernel.outputs)
    lifetimes = []
    for index, node in enumerate(nodes):
        uses = [i for i, region in enumerate(regions) if node in region]
        if not uses:
            return separate
        lifetimes.append((uses[0], uses[-1], index))
    ends, slots = [], list(separate)
    for first, last, index in sorted(lifetimes):
        slot = next((i for i, end in enumerate(ends) if end < first), len(ends))
        if slot == len(ends):
            ends.append(last)
        else:
            ends[slot] = last
        slots[index] = slot
    return tuple(slots) if len(ends) < len(nodes) else separate


@contextmanager
def previous_storage():
    from aks import sve_row_cache, sve_row_cost, sve_row_reuse
    with patch.object(sve_row_cache, 'row_cache_storage', syntactic_storage), \
         patch.object(sve_row_cost, 'row_cache_storage', syntactic_storage), \
         patch.object(sve_row_reuse, 'row_cache_storage', syntactic_storage):
        yield


class RetainedLifetimeTests(unittest.TestCase):
    def test_previous_planner_restores_every_imported_alias(self):
        from aks import sve_row_cache, sve_row_cost, sve_row_reuse
        modules = (sve_row_cache, sve_row_cost, sve_row_reuse)
        before = [m.row_cache_storage for m in modules]
        with previous_storage():
            self.assertTrue(all(m.row_cache_storage is syntactic_storage for m in modules))
        self.assertEqual([m.row_cache_storage for m in modules], before)

    def test_shadowed_lifetime_reuses_storage_but_direct_use_does_not(self):
        for direct_use in (False, True):
            graph, nodes = fixture(direct_use=direct_use)
            lowerer = SVEReductionLowerer(graph, SCHEDULE, TARGET)
            self.assertEqual(syntactic_storage(lowerer, nodes, enabled=True), (0, 1, 2))
            self.assertEqual(row_cache_storage(lowerer, nodes, enabled=True),
                             (0, 1, 2) if direct_use else (0, 1, 0))

    def test_default_selection_uses_released_slot(self):
        graph, nodes = fixture()
        with previous_storage():
            old = cached_row_nodes(SVEReductionLowerer(graph, SCHEDULE, TARGET))
        lowerer = SVEReductionLowerer(graph, SCHEDULE, TARGET)
        new = cached_row_nodes(lowerer)
        self.assertEqual(old, nodes[:2])
        self.assertEqual(new, nodes)
        self.assertEqual(len(set(row_cache_storage(lowerer, new))), 2)

    def test_emission_preserves_noninterfering_control(self):
        from llvmlite import binding
        for direct_use in (False, True):
            graph, _ = fixture(direct_use=direct_use)
            with previous_storage():
                old = lower_sve(graph, SCHEDULE, TARGET)
            new = lower_sve(graph, SCHEDULE, TARGET)
            self.assertLessEqual(new.workspace_bytes, old.workspace_bytes)
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                before, after = emitter().emit(old), emitter().emit(new)
                if direct_use:
                    self.assertEqual(before, after)
                else:
                    self.assertNotEqual(before, after)
            binding.parse_assembly(VectorLLVMEmitter().emit(new)).verify()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled SVE execution')
class NativeRetainedLifetimeTests(unittest.TestCase):
    def test_values_guards_replay_and_export(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        compiler = Compiler()
        backend = os.environ.get('AKS_LIFETIME_BACKEND', 'llvm')
        schedule = replace(SCHEDULE, output_layout='strided')
        for shape in ((3, 129), (2, 3, 257), (3, 4096)):
            for direct_use in (False, True):
                graph, _ = fixture(shape, direct_use)
                with previous_storage():
                    old = compiler.build(graph, backend=backend, schedule=schedule)
                new = compiler.build(graph, backend=backend, schedule=schedule)
                with tempfile.TemporaryDirectory() as tmp:
                    export_bundle(new, Path(tmp)/'bundle')
                    with patch.object(Compiler, 'build', side_effect=AssertionError('deployment compiled')):
                        loaded = OperatorBundle(Path(tmp)/'bundle').load()
                    data = np.linspace(-.5, .5, int(np.prod(shape))*2, dtype='f4').reshape((*shape[:-1], shape[-1]*2))
                    for values in (data[..., ::2], data[..., ::-2], np.asfortranarray(data[..., ::2])):
                        scratch = np.full(new.workspace_bytes+128, 91, 'u1')
                        guard = np.full(int(np.prod(shape))*2+32, 93, 'f4')
                        output = guard[16:-16:2].reshape(shape)
                        call = new.native(compiler).prepare(x=values, outputs=(output,), workspace=scratch[64:-64])
                        replay = loaded.prepare(x=values)
                        for special in (False, True):
                            if special:
                                values[...] = np.resize(np.array([np.inf, -np.inf, np.nan, -0., 0., 88., -104.], 'f4'), shape)
                            with np.errstate(all='ignore'):
                                expected = old(x=values)[0]
                                call()
                                exact_equal(output, expected)
                                exact_equal(replay()[0], expected)
                            for boundary in (scratch[:64], scratch[-64:]):
                                np.testing.assert_array_equal(boundary, 91)
                            for boundary in (guard[:16], guard[-16:], guard[17:-16:2]):
                                np.testing.assert_array_equal(boundary, 93)


if __name__ == '__main__':
    unittest.main()
