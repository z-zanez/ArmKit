"""Default geometry applies after pure/effectful compiler partitioning."""
from contextlib import contextmanager
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, jit, load_function, program_id
from aks.composition import plan_composition
from test_auto_schedule import TARGET, offline_compiler


@contextmanager
def previous():
    with patch('aks.auto_schedule._default_stage_geometry', side_effect=lambda stages, *args: stages):
        yield


def chain(a, b, c):
    x = (a @ b).relu()
    return x @ c, x.sum(1)


def grid_chain(a, b, c):
    x = (a @ b).relu()
    return x @ c + program_id(0).cast('f32'), x.sum(1)


def fixture(shape=(32, 64, 64, 33)):
    m, hidden, n, k = shape
    a, b, c = [input_tensor(name, dims) for name, dims in
               (('a', (m,k)), ('b', (k,hidden)), ('c', (hidden,n)))]
    return Kernel('stage_geometry', chain(a, b, c))


def arrays(shape=(32, 64, 64, 33), layout='C'):
    m, hidden, n, k = shape
    rng = np.random.default_rng(5238)
    values = [rng.normal(size=s).astype('f4')*.125 for s in ((m,k), (k,hidden), (hidden,n))]
    if layout == 'F': values = list(map(np.asfortranarray, values))
    if layout == 'negative': values = [a[::-1, ::-1] for a in values]
    return tuple(values)


def reference(a, b, c):
    x = np.maximum(a.astype('f8')@b.astype('f8'), 0)
    return x@c.astype('f8'), x.sum(1)


class DefaultStageGeometryTests(unittest.TestCase):
    def test_retiles_completed_stages_preserving_boundaries_and_graph(self):
        compiler = offline_compiler()
        for backend in ('c', 'llvm'):
            for shape in ((32,64,64,33), (17,33,9,19), (64,96,128,65)):
                graph = fixture(shape)
                # Isolate geometry here. Automatic worker selection runs after
                # retiling and may legitimately choose a different task grain.
                kwargs = dict(compiler=compiler, target=TARGET, backend=backend, workers=1)
                with previous(): old = plan_composition(graph, **kwargs)
                new = plan_composition(graph, **kwargs)
                self.assertEqual(old.dependencies, new.dependencies)
                self.assertEqual(old.output_ids, new.output_ids)
                self.assertEqual(old.intermediate_ids, new.intermediate_ids)
                self.assertEqual(len(old.stages), len(new.stages))
                for a, b in zip(old.stages, new.stages):
                    self.assertEqual(a.kernel.to_json(), b.kernel.to_json())
                    self.assertEqual(a.inputs, b.inputs)
                    self.assertEqual(a.outputs, b.outputs)
                    first, second = a.schedule.to_dict(), b.schedule.to_dict()
                    first.pop('tile', None)
                    second.pop('tile', None)
                    self.assertEqual(first, second)
                if shape[1] == 64:
                    self.assertEqual([s.schedule.tile[1] for s in new.stages if s.schedule.matrix_engine == 'sme'], [64,64])

    def test_explicit_schedule_and_unsupported_geometry_keep_old_path(self):
        compiler = offline_compiler()
        graph = fixture()
        matrix = Schedule(matrix_engine='sme', tile=(16,32,32), output_layout='strided')
        kwargs = dict(compiler=compiler, target=TARGET)
        with patch('aks.auto_schedule._default_stage_geometry', side_effect=AssertionError('explicit policy changed')):
            plan_composition(graph, matrix_schedule=matrix, **kwargs)
        original = compiler.inspect
        def reject(kernel, *, schedule, **options):
            if schedule.matrix_engine == 'sme' and schedule.tile[1] != 32:
                raise NotImplementedError('geometry unsupported')
            return original(kernel, schedule=schedule, **options)
        with patch.object(compiler, 'inspect', side_effect=reject):
            plan = plan_composition(graph, **kwargs)
        self.assertTrue(all(s.schedule.tile[1] == 32 for s in plan.stages if s.schedule.matrix_engine == 'sme'))

    def test_effect_order_and_native_grid_compilation_share_policy(self):
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        graph = fixture()
        token = assertion(as_tensor(0, 'i32'), input_tensor('ok', (), 'i32') > 0, 'stage check', 'stage:1')
        checked = Kernel('checked_stages', tuple(after(token, value) for value in graph.outputs))
        compiler = offline_compiler()
        with previous(): old = plan_composition(checked, compiler=compiler, target=TARGET)
        new = plan_composition(checked, compiler=compiler, target=TARGET)
        self.assertEqual(old.dependencies, new.dependencies)
        self.assertEqual([s.outputs for s in old.stages], [s.outputs for s in new.stages])
        from test_jit_function import JITFunctionTests
        fixture_test = JITFunctionTests()
        fixture_test.setUp()
        self.addCleanup(fixture_test.doCleanups)
        compiled = fixture_test.wrap(grid_chain, pool=fixture_test.fixture.pool)[3].compile(*arrays())
        self.assertTrue(compiled)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled Arm validation')
class NativeDefaultStageGeometryTests(unittest.TestCase):
    def test_source_grid_replay_and_exports(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        backend = os.environ.get('AKS_STAGE_GEOMETRY_BACKEND', 'llvm')
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'default-stage-geometry'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root/'cache')
        with NativePool(2, compiler=compiler, placement='single-numa') as pool:
            for grid in (False, True):
                for layout in ('C', 'F', 'negative'):
                    values = arrays(layout=layout)
                    with jit(grid_chain if grid else chain, compiler=compiler, backend=backend, pool=pool) as function:
                        entry = function[3] if grid else function
                        call = entry.prepare(*values)
                        for _ in range(2):
                            y, total = reference(*values)
                            expected = (y[None]+np.arange(3)[:,None,None], np.broadcast_to(total, (3,len(total)))) if grid else (y,total)
                            for actual, ref in zip(call(), expected):
                                np.testing.assert_allclose(actual, ref, rtol=4e-5, atol=4e-5)
                            values[0][...] *= .5
                        bundle = call.export(root/(str(grid)+'-'+layout))
                        with patch.object(Compiler, 'build', side_effect=AssertionError('compiled on reload')):
                            with load_function(bundle) as loaded:
                                y, total = reference(*values)
                                expected = (y[None]+np.arange(3)[:,None,None], np.broadcast_to(total, (3,len(total)))) if grid else (y,total)
                                for actual, ref in zip(loaded(*values), expected):
                                    np.testing.assert_allclose(actual, ref, rtol=4e-5, atol=4e-5)


if __name__ == '__main__':
    unittest.main()
