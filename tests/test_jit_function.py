"""Source-array JIT workflow; portable fixtures dispatch reference callbacks."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Schedule, jit, kernel
from test_auto_schedule import TARGET
import test_group


def affine(x, scale=2.0):
    return x * scale + 1


def structured(pair, enabled=True):
    left, right = pair
    if enabled:
        return left + right, [left.sum(1), right * 2]
    return left - right, [left.sum(1), right * 3]


@kernel
def helper(x):
    return x / (x.abs().max(1, keepdims=True) + .125)


def controlled(x, count):
    value = helper(x)
    for i in range(count):
        value = value * .5
    return value


def matrix(a, b, bias):
    return (a @ b + bias).relu()


def matrix_source_marker(backend):
    return 'llvm.aarch64.sme.mopa.nxv4f32' if backend == 'llvm' else 'svmopa_za32_f32'


class JITFunctionTests(unittest.TestCase):
    def setUp(self):
        # This fixture supplies fake binaries and an offline compiler.
        retained = patch('aks.runtime._automatic_native_prepared', new=lambda call, compiler: call)
        retained.start()
        self.addCleanup(retained.stop)
        fixture = test_group.GroupTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture, self.compiler = fixture, fixture.compiler

    def wrap(self, function, **options):
        return jit(function, compiler=self.compiler, target=TARGET, **options)

    def test_arrays_infer_types_shapes_defaults_and_cache(self):
        for backend in ('llvm', 'c'):
            function = self.wrap(affine, backend=backend)
            x = np.arange(21, dtype='f4').reshape(3, 7)[:, ::-1]
            compiled = function.compile(x)
            count = len(self.fixture.compiled)
            self.assertIs(function.compile(x.copy(), scale=2.0), compiled)
            self.assertEqual(count, len(self.fixture.compiled))
            np.testing.assert_array_equal(function(x), x * 2 + 1)
            np.testing.assert_array_equal(compiled(x.copy()), x * 2 + 1)
            self.assertIsNot(function.compile(x, 3.0), compiled)
            self.assertIsNot(function.compile(x[:, :3]), compiled)
            self.assertIsNot(function.compile(x.astype('f8')), compiled)
            with self.assertRaisesRegex(ValueError, 'specialization'):
                compiled(x, 3.0)

    def test_prepared_call_no_retrace_or_compile_and_buffer_guards(self):
        function = self.wrap(affine)
        x = np.arange(7, dtype='f4')
        output = np.empty_like(x)
        call = function.prepare(x, outputs=output)
        self.assertIs(call.outputs, output)
        with patch.object(function, 'compile', side_effect=AssertionError('recompiled')):
            for _ in range(3):
                x[:] *= .5
                self.assertIs(call(), output)
                np.testing.assert_array_equal(output, x*2+1)
        x.shape = (1, 7)
        with self.assertRaisesRegex(ValueError, 'metadata'):
            call()

    def test_nested_arguments_and_return_structure(self):
        function = self.wrap(structured)
        a, b = np.ones((2, 5), 'f4'), np.full((2, 5), 2, 'f4')
        outputs = (np.empty_like(a), [np.empty((2,), 'f4'), np.empty_like(b)])
        compiled = function.compile((a, b))
        result = compiled.prepare((a, b), outputs=outputs)()
        self.assertIs(type(result), tuple)
        self.assertIs(type(result[1]), list)
        self.assertIs(result[0], outputs[0])
        np.testing.assert_array_equal(result[0], a+b)
        np.testing.assert_array_equal(result[1][0], a.sum(1))
        with self.assertRaisesRegex(ValueError, 'structure'):
            compiled.prepare((a, b), outputs=list(outputs))

    def test_runtime_scalar_does_not_specialize_on_value(self):
        function = self.wrap(controlled)
        x = np.arange(15, dtype='f4').reshape(3, 5)
        count = np.array(1, 'i4')
        compiled = function.compile(x, count)
        first = compiled(x, count)
        count[...] = 3
        self.assertIs(function.compile(x, count), compiled)
        np.testing.assert_allclose(compiled(x, count), first*.25)

    def test_closure_changes_retrace_but_compiled_handle_is_frozen(self):
        offset = .5
        def closure(x):
            return x + offset
        function = self.wrap(closure)
        x = np.ones((3,), 'f4')
        first = function.compile(x)
        offset = 2.0
        second = function.compile(x)
        self.assertIsNot(first, second)
        np.testing.assert_array_equal(first(x), x+.5)
        np.testing.assert_array_equal(second(x), x+2)

    def test_unused_input_empty_and_explicit_schedule(self):
        def unused(x, ignored):
            return x + 1
        function = self.wrap(unused, schedule=Schedule())
        np.testing.assert_array_equal(function(np.ones((0, 3), 'f4'), np.ones((9,), 'i4')),
                                      np.ones((0, 3), 'f4'))

    def test_managed_parallel_schedule_uses_existing_pool(self):
        function = self.wrap(affine, pool=self.fixture.pool,
            schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1), threads=2, task_rows=2))
        x = np.arange(35, dtype='f4').reshape(5, 7)
        np.testing.assert_array_equal(function(x), x*2+1)
        self.assertFalse(self.fixture.errors)

    def test_invalid_dtype_signature_and_alias_rejected(self):
        function = self.wrap(affine)
        for dtype in ('complex64', 'object', '>f4'):
            with self.assertRaisesRegex(TypeError, 'dtype'):
                function.compile(np.ones((3,), dtype))
        with self.assertRaises(TypeError): function.compile(unknown=np.ones((3,), 'f4'))
        x = np.ones((4,), 'f4')
        with self.assertRaisesRegex(ValueError, 'overlap'):
            function.prepare(x[:3], outputs=x[1:])
        parallel = self.wrap(affine, schedule=Schedule(threads=2))
        self.assertIsNone(parallel.pool)  # Construct resources only when compiling.

    def test_source_inspection_uses_saved_artifact(self):
        function = self.wrap(affine)
        compiled = function.compile(np.ones((3,), 'f4'))
        with tempfile.TemporaryDirectory() as directory:
            compiled.executable.library = Path(directory)/'kernel.so'
            (Path(directory)/'kernel.ll').write_text('; actual saved source\n', encoding='utf-8')
            self.assertEqual(compiled.get_kernel_source(), '; actual saved source\n')

    def test_explain_reports_selected_contract(self):
        compiled = self.wrap(affine).compile(np.ones((3,), 'f4'))
        report = compiled.explain()
        self.assertEqual(report['backend'], 'llvm')
        self.assertEqual(report['kind'], 'kernel')
        self.assertEqual(report['workspace_bytes'], compiled.workspace_bytes)
        self.assertEqual(tuple(report['input_names']), compiled.input_names)
        self.assertEqual(report['schedule']['matrix_engine'], compiled.schedule.matrix_engine)

    def test_export_reuses_native_bundle_contract(self):
        compiled = self.wrap(affine).compile(np.ones((3,), 'f4'))
        self.assertEqual(compiled.input_names, ('_aks_arg_0',))
        with patch('aks.function_bundle.export_function', return_value='published') as export:
            self.assertEqual(compiled.export('new-bundle'), 'published')
            export.assert_called_once_with(compiled, 'new-bundle')

    def test_matrix_source_check_uses_backend_spelling(self):
        for backend in ('llvm', 'c'):
            compiled = self.wrap(matrix, backend=backend).compile(
                np.ones((17, 5), 'f4'), np.ones((5, 9), 'f4'), np.ones((9,), 'f4'))
            source, _, _ = self.compiler._source(compiled.kernel, backend, compiled.schedule, TARGET)
            self.assertTrue(matrix_source_marker(backend) in source, 'missing matrix intrinsic for '+backend)

    def test_inherited_handles_reject_before_using_parent_state(self):
        function = self.wrap(affine)
        x = np.ones((3,), 'f4')
        compiled = function.compile(x)
        prepared = compiled.prepare(x)
        with patch('os.getpid', return_value=os.getpid()+1):
            with self.assertRaisesRegex(RuntimeError, 'inherited across fork'):
                function.compile(x)
            with self.assertRaisesRegex(RuntimeError, 'inherited across fork'):
                compiled(x)
            with self.assertRaisesRegex(RuntimeError, 'inherited across fork'):
                prepared()
        np.testing.assert_array_equal(prepared(), x*2+1)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeJITFunctionTests(unittest.TestCase):
    def test_source_to_native_cache_replay_and_artifacts(self):
        from aks.runtime import Compiler
        from aks.target import Target
        compiler, target = Compiler(), Target.host()
        for backend in ('llvm', 'c'):
            function = jit(matrix, compiler=compiler, target=target, backend=backend)
            a = np.arange(85, dtype='f4').reshape(17, 5)[:, ::-1]/64
            b = np.arange(45, dtype='f4').reshape(5, 9)/64
            bias = np.full((9,), -.25, 'f4')
            compiled = function.compile(a, b, bias)
            self.assertEqual(compiled.schedule.matrix_engine, 'sme')
            self.assertIs(function.compile(a.copy(), b, bias), compiled)
            first = function(a, b, bias)
            previous = first.copy()
            updated = function(a * .5, b, bias)
            self.assertFalse(np.shares_memory(first, updated))
            np.testing.assert_array_equal(first, previous)
            np.testing.assert_allclose(updated, np.maximum((a * .5) @ b + bias, 0), rtol=2e-5, atol=2e-5)
            prepared = compiled.prepare(a, b, bias)
            with patch.object(compiler, '_source', side_effect=AssertionError('inspection lowered')), \
                 patch.object(Target, 'host', side_effect=AssertionError('inspection queried host')):
                report = compiled.explain()
            self.assertEqual(report['workspace_bytes'], compiled.workspace_bytes)
            self.assertEqual(report['backend'], backend)
            for _ in range(3):
                np.testing.assert_allclose(prepared(), np.maximum(a@b+bias, 0), rtol=2e-5, atol=2e-5)
                a *= .5
            source = compiled.get_kernel_source()
            self.assertTrue(matrix_source_marker(backend) in source, 'missing matrix intrinsic for '+backend)
            from aks import OperatorBundle
            with tempfile.TemporaryDirectory() as directory:
                destination = Path(directory)/'exported'
                compiled.export(destination)
                with patch.object(Compiler, '__init__', side_effect=AssertionError('constructed compiler')), \
                     patch.object(Compiler, 'build', side_effect=AssertionError('compiled during deployment')):
                    loaded = OperatorBundle(destination).load()
                    inputs = dict(zip(compiled.input_names, (a, b, bias)))
                    expected = np.maximum(a@b+bias, 0)
                    np.testing.assert_allclose(loaded(**inputs)[0], expected, rtol=2e-5, atol=2e-5)
            vector = jit(controlled, compiler=compiler, target=target, backend=backend)
            count = np.array(3, 'i4')
            np.testing.assert_allclose(vector(a, count), a/(np.max(np.abs(a), axis=1, keepdims=True)+.125)/8,
                                       rtol=2e-5, atol=2e-5)
            print('SOURCE_JIT_WORKFLOW_PASS', backend, flush=True)


if __name__ == '__main__':
    unittest.main()
