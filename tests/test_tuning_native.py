import copy
import ctypes
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import (ConfirmationPolicy, CpuTopology, Kernel, PreflightPolicy, Schedule,
                 TuningConfig, TuningDatabase, input_tensor, load_tuning_report,
                 restore_tuning, tune_cached)
from aks.native_timing import NativeTimer, _TimingResult
from aks.runtime import PreparedCall
from aks.tuning import _validate_report
from aks.tuning_database import _report_key
import test_tuning as tuning_tests


class NativeObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.fixture = tuning_tests.TuningTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.timer = patch('aks.native_timing.NativeTimer').start()
        self.addCleanup(patch.stopall)
        self.timer.return_value.evidence = dict(path='test-timer.so', sha256='a'*64,
                                               clock='CLOCK_MONOTONIC_RAW', abi=1)
        def measure(call, repetitions):
            before = self.fixture.clock
            for _ in range(repetitions): call()
            return (self.fixture.clock - before) / repetitions
        self.timer.return_value.measure.side_effect = measure

    def test_native_report_and_separate_keys(self):
        checked = self.fixture.run_tune().report
        native = self.fixture.run_tune(objective='native').report
        self.assertEqual(native['schema'], 4)
        self.assertEqual(native['timing'], 'native-prepared-monotonic-raw-ns')
        self.assertEqual(native['candidates'][0]['samples_ns'], checked['candidates'][0]['samples_ns'])
        self.assertEqual(_validate_report(native), native)
        self.assertNotEqual(_report_key(native), _report_key(checked))
        db = TuningDatabase(Path(self.fixture.temp.name) / 'policies.sqlite3')
        for report in (checked, native):
            record = db.publish(report)
            self.assertEqual(db.lookup(record.key).report, report)
        for schema, timing in ((3,native['timing']), (4,checked['timing'])):
            with self.assertRaises(ValueError): _validate_report({**native,'schema':schema,'timing':timing})
        for field,value in (('sha256','oops'),('clock','wall'),('abi',2),('path','')):
            bad = copy.deepcopy(native)
            bad['native_timer'][field] = value
            with self.assertRaisesRegex(ValueError,'timer'): _validate_report(bad)

    def test_invalid_objective_fails_before_build(self):
        for value in (None, [], 1, 'fast', 'Native'):
            with self.assertRaisesRegex(ValueError,'objective'):
                self.fixture.run_tune(objective=value)
        self.assertFalse(self.fixture.builds)
        self.timer.assert_not_called()

    def test_default_never_constructs_native_timer(self):
        self.fixture.run_tune()
        self.timer.assert_not_called()

    def test_native_timed_wrong_outputs_abort(self):
        def wrong(call, repetitions):
            self.fixture.wrong = True
            call()
            return 1
        self.timer.return_value.measure.side_effect = wrong
        with self.assertRaises(AssertionError): self.fixture.run_tune(objective='native')

    def test_restore_requires_explicit_matching_objective(self):
        f = self.fixture
        result = f.run_tune(objective='native')
        path = Path(f.temp.name) / 'native.json'
        result.save(path)
        options = dict(compiler=f.compiler,reference=(f.x*2,),rtol=0,atol=0,
                       environment={'memory':'test-stub'},target=f.target)
        with self.assertRaisesRegex(ValueError,'objective mismatch'):
            restore_tuning(path,f.kernel,{'x':f.x},f.configs,**options)
        restored = restore_tuning(path,f.kernel,{'x':f.x},f.configs,objective='native',**options)
        self.assertTrue(restored.reused)
        self.assertEqual(load_tuning_report(path),result.report)


class TimerGuardTests(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace
        self.x = np.arange(8,dtype='f4')
        self.out = np.empty_like(self.x)
        self.callback = ctypes.CFUNCTYPE(ctypes.c_int,ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),ctypes.POINTER(ctypes.c_int64),ctypes.c_void_p)(lambda *args:0)
        kernel = Kernel('timer_guard', input_tensor('x', self.x.shape) + 1)
        self.executable = SimpleNamespace(_check_target=lambda target:None,_call=self.callback,
                                          kernel=kernel)
        self.call = PreparedCall(self.executable,(self.x,),(self.out,),np.empty(0,'f4'))
        self.timer = NativeTimer.__new__(NativeTimer)
        self.calls = 0
        def run(task, repetitions, result):
            self.calls += 1
            self.assertTrue(self.call._lock.locked())
            record = ctypes.cast(result,ctypes.POINTER(_TimingResult)).contents
            record.elapsed_ns,record.completed = 1000,repetitions
            return 0
        self.timer._handle = SimpleNamespace(aks_time_serial=run)

    def test_valid_count_and_guarded_native_batch(self):
        self.assertEqual(self.timer.measure(self.call,4),250)
        self.assertFalse(self.call._lock.locked())
        for value in (0,-1,True,1.5,1<<64):
            with self.assertRaises(ValueError): self.timer.measure(self.call,value)
        self.assertEqual(self.calls,1)

    def test_metadata_and_lock_rejected_before_native_call(self):
        self.x.shape = (2,4)
        with self.assertRaisesRegex(ValueError,'metadata'): self.timer.measure(self.call,1)
        self.x.shape = (8,)
        with self.call._claim():
            with self.assertRaisesRegex(RuntimeError,'already in use'): self.timer.measure(self.call,1)
        self.assertEqual(self.calls,0)

    def test_status_and_incomplete_batch_release_guard(self):
        def failed(task,repetitions,result):
            ctypes.cast(result,ctypes.POINTER(_TimingResult)).contents.status = 7
            return 0
        self.timer._handle.aks_time_serial = failed
        with self.assertRaisesRegex(RuntimeError,'status 7'): self.timer.measure(self.call,3)
        self.assertFalse(self.call._lock.locked())
        self.timer._handle.aks_time_serial = lambda *args:0
        with self.assertRaisesRegex(RuntimeError,'invalid native'): self.timer.measure(self.call,3)
        self.assertFalse(self.call._lock.locked())


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1','scheduled SME job required')
class NativeTimingIntegrationTests(unittest.TestCase):
    def test_backends_parallel_policies_and_objective_cache(self):
        from aks.pool import NativePool, PoolError
        from aks.runtime import Compiler
        compiler = Compiler()
        rng = np.random.default_rng(92522)
        with tempfile.TemporaryDirectory() as directory:
            db = TuningDatabase(Path(directory)/'policies.sqlite3')
            with NativePool(2,cpus=CpuTopology.host().select(2,policy='compact'),compiler=compiler) as pool:
                for backend in ('llvm','c'):
                    for threads,policy in ((1,'dynamic'),(2,'static'),(2,'dynamic'),(2,'caller')):
                        a = rng.uniform(-1,1,(33,38)).astype('f4')[:,::-2]
                        b = rng.uniform(-1,1,(38,65)).astype('f4')[::2]
                        kernel = Kernel('native_tuned', (input_tensor('a',a.shape) @ input_tensor('b',b.shape)+.25).relu())
                        configs = tuple(TuningConfig(Schedule(matrix_engine='sme',tile=(16,64,32),
                            threads=threads,task_policy=policy,packing_order=order),backend) for order in ('source','panel-split'))
                        ref = np.maximum(a.astype('f8') @ b.astype('f8')+.25,0)
                        options = dict(database=db,compiler=compiler,pool=pool,target=pool.target,
                            environment={'memory':'caller-default-first-touch'},rtol=2e-5,atol=2e-4,
                            rounds=4,repetitions=3,max_seconds=240,
                            policy=ConfirmationPolicy(0,rounds=32),preflight=PreflightPolicy())
                        keys = []
                        for objective in ('checked','native'):
                            first = tune_cached(kernel,{'a':a,'b':b},configs,reference=(ref,),objective=objective,**options)
                            keys.append(first.cache_key)
                            self.assertFalse(first.reused)
                            _validate_report(first.report)
                            a[:] = rng.uniform(-1,1,a.shape)
                            ref = np.maximum(a.astype('f8') @ b.astype('f8')+.25,0)
                            with patch('aks.tuning_database.tune',side_effect=AssertionError('search on hit')), \
                                 patch('subprocess.run',side_effect=AssertionError('compile on hit')):
                                restored = tune_cached(kernel,{'a':a,'b':b},configs,reference=(ref,),objective=objective,**options)
                            self.assertTrue(restored.reused)
                            np.testing.assert_allclose(restored.call()[0],ref,rtol=2e-5,atol=2e-4)
                        self.assertNotEqual(*keys)
                        timer = NativeTimer(compiler)
                        self.assertGreater(timer.measure(restored.call,5),0)
                        np.testing.assert_allclose(restored.call.outputs[0],ref,rtol=2e-5,atol=2e-4)
                        a.shape = (3,11,19)
                        with self.assertRaisesRegex(ValueError,'metadata'): timer.measure(restored.call,2)
                        a.shape = (33,19)
                        if threads == 2:
                            pid = pool._pid
                            pool._pid = -1
                            try:
                                with self.assertRaises(PoolError): timer.measure(restored.call,2)
                            finally: pool._pid = pid
                            self.assertEqual(pool._borrowed,0)
                closed_call = restored.call
            with self.assertRaisesRegex(RuntimeError,'closed'): timer.measure(closed_call,2)

    def test_zero_size_multioutput_and_native_failure(self):
        from aks.runtime import Compiler
        compiler = Compiler()
        timer = NativeTimer(compiler)
        for backend in ('llvm','c'):
            for size in (0,17):
                x = np.arange(size,dtype='f4')
                node = input_tensor('x',x.shape)
                executable = compiler.build(Kernel('timer_outputs',(node+1,node*2)),backend=backend)
                call = executable.prepare(x=x)
                self.assertGreater(timer.measure(call,3),0)
                np.testing.assert_array_equal(call.outputs[0],x+1)
                np.testing.assert_array_equal(call.outputs[1],x*2)
        calls = []
        original = executable._call
        callback = ctypes.CFUNCTYPE(ctypes.c_int,ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),ctypes.POINTER(ctypes.c_int64),ctypes.c_void_p)
        def fail(*args):
            calls.append(1)
            return 0 if len(calls) < 3 else -9
        executable._call = callback(fail)
        try:
            with self.assertRaisesRegex(RuntimeError,'status -9'): timer.measure(call,7)
            self.assertEqual(len(calls),3)
            self.assertFalse(call._lock.locked())
        finally: executable._call = original
