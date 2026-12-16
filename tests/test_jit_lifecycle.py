"""Default source resources, close/fork guards and owned/borrowed lifetimes."""

from contextlib import contextmanager
import gc
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

import numpy as np

from aks import Schedule, jit, load_function
from aks.pool import NativePool
import test_jit_function
from test_jit_function import affine
from test_jit_composition import mlp, samples, expected_mlp, check_outputs


class JITLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_jit_function.JITFunctionTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.pool = self.fixture.fixture.pool

    @contextmanager
    def pool_factory(self):
        def initialize(instance, workers=1, **kwargs):
            instance.__dict__.update(self.pool.__dict__)
            instance.cpus = tuple(range(workers))
            instance.close = Mock(wraps=instance.close)
        with patch.object(NativePool, '__init__', autospec=True, side_effect=initialize) as factory, \
             patch('aks.shared_pool.acquire', side_effect=lambda workers, **kwargs: NativePool(workers, **kwargs)):
            yield factory

    def test_serial_is_lazy_context_and_handles_reject_close(self):
        x = np.ones(7, 'f4')
        with self.pool_factory() as factory:
            with self.fixture.wrap(affine) as function:
                compiled = function.compile(x)
                call = compiled.prepare(x)
                np.testing.assert_array_equal(call(), x*2+1)
                factory.assert_not_called()
            for action in (lambda: function(x), lambda: function.compile(x),
                           lambda: compiled.prepare(x), lambda: compiled.export('not-created'), call):
                with self.assertRaisesRegex(RuntimeError, 'closed'): action()
            call.close()
            call.close()
            function.close()

    def test_prepared_close_releases_storage_but_not_returned_outputs(self):
        function = self.fixture.wrap(affine)
        x = np.ones(7, 'f4')
        storage = weakref.ref(x)
        call = function.prepare(x)
        output = call()
        del x
        self.assertIsNotNone(storage())
        call.close()
        gc.collect()
        self.assertIsNone(storage())
        np.testing.assert_array_equal(output, np.full(7, 3, 'f4'))
        for action in (call, lambda: call.outputs, lambda: call.export('not-created'), call.__enter__):
            with self.assertRaisesRegex(RuntimeError, 'closed'): action()
        np.testing.assert_array_equal(function(np.ones(7, 'f4')), output)

    def test_parallel_pool_is_owned_once_and_borrowed_pool_is_not_closed(self):
        x = np.arange(35, dtype='f4').reshape(5, 7)
        schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1), threads=2, task_rows=2)
        with self.pool_factory() as factory:
            with self.fixture.wrap(affine, schedule=schedule) as function:
                self.assertIsNone(function.pool)
                compiled = function.compile(x)
                self.assertIs(compiled, function.compile(x))
                with compiled.prepare(x) as call:
                    np.testing.assert_array_equal(call(), x*2+1)
                factory.assert_called_once()
                function.pool.close.assert_not_called()
            function.pool.close.assert_called_once()

    def test_borrowed_pool_and_cache_eviction_preserve_prepared_call(self):
        x = np.ones(3, 'f4')
        with patch.object(self.pool, 'close', wraps=self.pool.close) as close:
            function = self.fixture.wrap(affine, pool=self.pool, schedule=Schedule())
            call = function.prepare(x)
            function._compiled.clear()
            np.testing.assert_array_equal(call(), x*2+1)
            function.close()
            close.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, 'closed'): call()
            call.close()

    def test_default_composition_owns_one_worker_and_reuses_specialization(self):
        arrays = samples()
        with self.pool_factory() as factory:
            with self.fixture.wrap(mlp) as function:
                compiled = function.compile(*arrays)
                self.assertIsNone(compiled.schedule)
                from aks.resources import host_domain
                _, expected_cpus = host_domain()
                self.assertEqual(tuple(function.pool.cpus), tuple(expected_cpus))
                self.assertIs(compiled, function.compile(*arrays))
                with compiled.prepare(*arrays) as call:
                    check_outputs(call(), expected_mlp(*arrays))
                    check_outputs(call(), expected_mlp(*arrays))
                factory.assert_called_once()

    def test_failed_build_closes_new_pool_without_hiding_failure(self):
        with self.pool_factory() as factory:
            function = self.fixture.wrap(mlp)
            with patch('aks.composition.CompositionPlan.build', side_effect=RuntimeError('build failed')):
                with self.assertRaisesRegex(RuntimeError, 'build failed'): function.compile(*samples())
            self.assertIsNone(function.pool)
            self.assertFalse(function._owned_pool)
            self.assertFalse(function._compiled)
            factory.call_args.args[0].close.assert_called_once()

    def test_factory_preserves_constructor_after_scope(self):
        original = NativePool.__new__
        with self.pool_factory():
            temporary = NativePool(1)
        self.assertIs(NativePool.__new__, original)
        with patch.object(NativePool, '__init__', autospec=True, return_value=None):
            instance = NativePool(2)
        self.assertIsInstance(instance, NativePool)
        temporary.close()

    def test_registered_operator_retains_function_owner(self):
        function = self.fixture.wrap(affine)
        compiled = function.compile(np.ones(3, 'f4'))
        owner = weakref.ref(function)
        operator = SimpleNamespace()
        module = SimpleNamespace(register_executable=Mock(return_value=operator))
        with patch.dict(sys.modules, {'aks.torch': module}):
            self.assertIs(compiled.register_torch('lifecycle::affine'), operator)
        del compiled, function
        gc.collect()
        self.assertIsNotNone(owner())
        self.assertIs(operator._source_owner, owner())
        operator._source_owner.close()

    def test_close_waits_for_inflight_call_and_fork_checks_precede_locks(self):
        function = self.fixture.wrap(affine)
        call = function.prepare(np.ones(7, 'f4'))
        entered, release, closed = threading.Event(), threading.Event(), threading.Event()
        errors = []
        native = call.native_call
        class BlockingCall:
            outputs = native.outputs
            def __call__(self):
                entered.set()
                if not release.wait(5): raise RuntimeError('test wait timed out')
                return native()
        object.__setattr__(call, 'native_call', BlockingCall())
        def execute():
            try: call()
            except BaseException as exc: errors.append(exc)
        def finish():
            try: function.close(); closed.set()
            except BaseException as exc: errors.append(exc)
        runner = threading.Thread(target=execute)
        closer = threading.Thread(target=finish)
        runner.start()
        self.assertTrue(entered.wait(5))
        closer.start()
        try:
            self.assertFalse(closed.wait(.05))
        finally:
            release.set()
            runner.join(5)
            closer.join(5)
        self.assertFalse(runner.is_alive() or closer.is_alive())
        self.assertFalse(errors)
        self.assertTrue(closed.is_set())
        with patch('os.getpid', return_value=os.getpid()+1), \
             patch.object(function, '_lock') as lock:
            for action in (function.close, call.close, lambda: function.compile(np.ones(1, 'f4'))):
                with self.assertRaisesRegex(RuntimeError, 'fork'): action()
            lock.__enter__.assert_not_called()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled Arm execution')
class NativeJITLifecycleTests(unittest.TestCase):
    def test_owned_parallel_and_default_composition_export_both_backends(self):
        from aks.runtime import Compiler
        np.testing.assert_array_equal([1], [1])  # Initialize NumPy before compilation guards.
        compiler = Compiler()
        for backend in ('llvm', 'c'):
            arrays = samples()
            with jit(mlp, compiler=compiler, backend=backend) as function:
                compiled = function.compile(*arrays)
                self.assertIsNone(compiled.schedule)
                from aks.resources import host_domain
                _, expected_cpus = host_domain()
                self.assertEqual(tuple(function.pool.cpus), tuple(expected_cpus))
                self.assertIs(compiled, function.compile(*arrays))
                with compiled.prepare(*arrays) as call:
                    result = call()
                    check_outputs(result, expected_mlp(*arrays))
                    with tempfile.TemporaryDirectory() as temporary:
                        destination = Path(temporary)/'owned-program'
                        call.export(destination)
                        with patch.object(Compiler, '__init__', side_effect=AssertionError('compiler on load')):
                            with load_function(destination) as loaded:
                                check_outputs(loaded(*arrays), expected_mlp(*arrays))
                pool = function.pool
            self.assertFalse(pool._pointer)
            check_outputs(result, expected_mlp(*arrays))
            with self.assertRaisesRegex(RuntimeError, 'closed'): compiled(*arrays)
            schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1), threads=2, task_rows=2)
            x = arrays[0]
            with jit(affine, compiler=compiler, backend=backend, schedule=schedule) as function:
                with function.prepare(x) as call:
                    np.testing.assert_allclose(call(), x*2+1)
                    np.testing.assert_allclose(call(), x*2+1)
                self.assertEqual(len(function.pool.cpus), 2)
                pool = function.pool
            self.assertFalse(pool._pointer)
            print('NATIVE_JIT_LIFECYCLE_PASS', backend, flush=True)


if __name__ == '__main__': unittest.main()
