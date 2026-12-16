"""Direct structured SME preserves mutable source JIT contracts."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Schedule, jit, load_function
import test_mutable_jit_composition as fixtures
from test_mutable_jit_composition import (CC, HAVE_LLVM, check_update, expected_update,
                                         samples, update_product)


class MutableDirectTests(unittest.TestCase):
    def fixture(self, generated=False):
        cls = fixtures.HostGeneratedMutableCompositionTests if generated else fixtures.MutableJITCompositionTests
        fixture = cls()
        fixture.force_composition = False
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        return fixture

    def check_path(self, generated):
        fixture = self.fixture(generated)
        from llvmlite import binding
        from test_auto_schedule import TARGET
        for backend in ('c', 'llvm'):
            for strided in (False, True):
                arrays = samples()
                reference = tuple(a.copy() for a in arrays)
                options = dict(schedule=Schedule(matrix_engine='sme', output_layout='strided')) if strided else {}
                function = fixture.wrap(backend=backend, **options)
                compiled = function.compile(*arrays)
                self.assertEqual(compiled.schedule.matrix_engine, 'sme')
                self.assertIs(function.compile(*arrays), compiled)
                np.testing.assert_array_equal(arrays[2], reference[2])
                source, _, _ = fixture.fixture.compiler._source(compiled.kernel, 'llvm', compiled.schedule, TARGET)
                binding.parse_assembly(source).verify()
                backing = np.full((2, 4), -57, 'f4')
                output = (backing[:, ::-2], [np.empty((), 'f4') for _ in range(3)]) if strided else None
                call = compiled.prepare(*arrays, outputs=output)
                with patch.object(fixture.fixture.compiler, 'build', side_effect=AssertionError('recompiled')):
                    for count in (2, 0, 3):
                        arrays[3][...] = reference[3][...] = count
                        check_update(call(), expected_update(*reference))
                        np.testing.assert_array_equal(arrays[2], reference[2])
                        if strided:
                            np.testing.assert_array_equal(backing[:, ::2], -57)
                call.close()
                with self.assertRaisesRegex(RuntimeError, 'closed'):
                    call()

    def test_default_direct_path_and_explicit_output_layout(self):
        self.check_path(False)

    @unittest.skipUnless(CC and HAVE_LLVM, 'host C compiler and llvmlite required')
    def test_generated_direct_path_preserves_writes(self):
        self.check_path(True)

    def test_direct_build_failure_does_not_execute_or_cache(self):
        fixture = self.fixture()
        arrays = samples()
        before = arrays[2].copy()
        function = fixture.wrap()
        with patch.object(fixture.fixture.compiler, 'build', side_effect=RuntimeError('build failed')):
            with self.assertRaisesRegex(RuntimeError, 'build failed'):
                function.compile(*arrays)
        self.assertFalse(function._compiled)
        np.testing.assert_array_equal(arrays[2], before)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeMutableDirectTests(unittest.TestCase):
    def test_mutation_strided_outputs_and_compiler_free_replay(self):
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'mutable-direct'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root / 'cache')
        for backend in ('c', 'llvm'):
            for strided in (False, True):
                arrays = samples()
                reference = tuple(a.copy() for a in arrays)
                options = dict(schedule=Schedule(matrix_engine='sme', output_layout='strided')) if strided else {}
                backing = np.full((2, 4), -57, 'f4')
                output = (backing[:, ::-2], [np.empty((), 'f4') for _ in range(3)]) if strided else None
                path = root / ('bundle-' + backend + '-' + str(strided))
                with jit(update_product, compiler=compiler, backend=backend, **options) as function:
                    compiled = function.compile(*arrays)
                    self.assertEqual(compiled.schedule.matrix_engine, 'sme')
                    with compiled.prepare(*arrays, outputs=output) as call:
                        for count in (0, 2, 3):
                            arrays[3][...] = reference[3][...] = count
                            check_update(call(), expected_update(*reference))
                            np.testing.assert_array_equal(arrays[2], reference[2])
                        call.export(path)
                with patch.object(Compiler, 'build', side_effect=AssertionError('export recompiled')):
                    with load_function(path) as loaded:
                        for _ in range(2):
                            check_update(loaded(*arrays, outputs=output), expected_update(*reference))
                            np.testing.assert_array_equal(arrays[2], reference[2])
                            if strided:
                                np.testing.assert_array_equal(backing[:, ::2], -57)


if __name__ == '__main__':
    unittest.main()
