"""Isolated search preserves caller storage and kills hung native workers."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from aks import (Buffer, ConfirmationPolicy, IsolatedTuningError, IsolatedTuningTimeout,
                 Kernel, Schedule, TuningConfig, atomic_add, atomic_load, input_tensor, jit, tune_isolated)
from aks.isolated_tuning import _supervise
from aks.tuning_progress import observe, notify
from aks.tuning_transport import snapshot, restore
import test_composition_equivalence
import test_tuning


def never_returns(buffer: Buffer, limit):
    while atomic_add(buffer, 0, 0) < limit:
        atomic_add(buffer, 1, 1)
    return atomic_load(buffer, 0)


class TuningTransportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_aliases_signed_strides_readonly_empty_and_nested_counts(self):
        base = np.arange(40, dtype='f4')
        a, b = base[3:30:2], base[27:0:-2]
        read = a.view()
        read.flags.writeable = False
        zero = np.empty((0, 7), 'i4')
        original = dict(inputs={'a':a, 'b':b, 'read':read}, reference={1:(a, [b, zero])}, workspace=None)
        record = snapshot(original, self.root/'arrays', 4096)
        actual = restore(record, self.root/'arrays', 4096)
        self.assertIs(actual['inputs']['a'], actual['reference'][1][0])
        self.assertFalse(actual['inputs']['read'].flags.writeable)
        self.assertEqual(actual['reference'][1][1][1].shape, (0, 7))
        for name in original['inputs']:
            left, right = original['inputs'][name], actual['inputs'][name]
            np.testing.assert_array_equal(left, right)
            self.assertEqual(left.strides, right.strides)
            self.assertEqual(left.ctypes.data % 64, right.ctypes.data % 64)
        self.assertTrue(np.shares_memory(actual['inputs']['a'], actual['inputs']['b']))
        actual['inputs']['a'][0] = -99
        self.assertEqual(actual['inputs']['read'][0], -99)
        self.assertEqual(a[0], 3)

    def test_snapshot_budget_is_span_not_logical_nbytes(self):
        array = np.ones(1024, 'f4')[::512]
        with self.assertRaisesRegex(ValueError, 'spans'):
            snapshot(array, self.root/'limited', 8)
        self.assertFalse((self.root/'limited').exists())

    def test_corrupt_storage_view_and_tree_are_rejected(self):
        record = snapshot(np.arange(7, dtype='i4'), self.root/'arrays', 100)
        for field, value in (('storage', 99), ('offset', 100), ('strides', [100]), ('dtype','O')):
            bad = deepcopy(record)
            bad['views'][0][field] = value
            with self.subTest(field=field), self.assertRaises((ValueError, TypeError)):
                restore(bad, self.root/'arrays', 100)
        bad = deepcopy(record)
        bad['tree'] = ['array', -1]
        with self.assertRaises(ValueError): restore(bad, self.root/'arrays', 100)
        (self.root/'arrays/0.npy').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            restore(record, self.root/'arrays', 100)

    def test_object_and_nonarray_payloads_rejected(self):
        for value in (np.array([object()], dtype=object), 'raw', {True: np.ones(1)}):
            with self.subTest(value=type(value)), self.assertRaises((ValueError, TypeError)):
                snapshot(value, self.root/'invalid', 4096)

    def test_progress_scope_restores_and_reports_candidate_phases(self):
        outer, inner = [], []
        with observe(outer.append):
            notify(1, 'preparation')
            with self.assertRaises(RuntimeError), observe(inner.append):
                notify(2, 'initial-check')
                raise RuntimeError('scope exit')
            notify(1, 'measurement')
        notify(9, 'ignored')
        self.assertEqual([v['candidate'] for v in outer], [1,1])
        self.assertEqual(inner, [dict(candidate=2, phase='initial-check')])

    def test_existing_tuner_notifies_outside_clocked_calls(self):
        f = test_tuning.TuningTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        seen = []
        with observe(seen.append):
            result = f.run_tune()
        self.assertEqual({e['phase'] for e in seen}, {'preparation','initial-check','warmup','measurement','final-check'})
        self.assertEqual(seen[-1]['candidate'], result.report['selected'])


@unittest.skipUnless(sys.platform == 'linux', 'Linux process-group supervision required')
class SupervisorTests(unittest.TestCase):
    def test_success_and_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as temporary:
            for code in (0, 3):
                result, elapsed = _supervise([sys.executable,'-I','-c',f'raise SystemExit({code})'],
                                            10, Path(temporary)/f'{code}.log')
                self.assertEqual(result, code)
                self.assertGreater(elapsed, 0)

    def test_timeout_kills_compiler_like_descendant(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            command = ('import subprocess,sys,time; from pathlib import Path; '
                       'p=subprocess.Popen([sys.executable,"-I","-c","import time; time.sleep(60)"]); '
                       'Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(60)')
            with self.assertRaises(subprocess.TimeoutExpired):
                _supervise([sys.executable,'-I','-c',command,str(root/'pid')], 1.5, root/'run.log')
            pid = int((root/'pid').read_text())
            proc = Path(f'/proc/{pid}/stat')
            for _ in range(100):
                if not proc.exists() or proc.read_text().split(')')[-1].split()[0] == 'Z': break
                time.sleep(.01)
            else: self.fail('descendant remains running after timeout')


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm job required')
class NativeIsolatedTuningTests(unittest.TestCase):
    def setUp(self):
        from aks.runtime import Compiler
        self.root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'isolated-tuning'
        self.root.mkdir(parents=True, exist_ok=True)
        self.compiler = Compiler(cache_dir=self.root/'caller-cache')

    def options(self, name, reference):
        return dict(directory=self.root/name, compiler=self.compiler, reference=reference,
            rtol=1e-5, atol=1e-5, environment={'scope':'isolated-correctness-only'}, max_seconds=90,
            tuning=dict(rounds=2, repetitions=2, warmups=0, policy=ConfirmationPolicy(0)))

    def test_both_backends_serial_parallel_composition_export(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        x = input_tensor('x', (9, 7))
        kernel = Kernel('isolated_affine', x*2+1)
        for backend in ('c', 'llvm'):
            for threads, composition in ((1,False),(2,False),(1,True)):
                name = f'{backend}-{threads}-{int(composition)}'
                if composition:
                    graph, configs = test_composition_equivalence.fixture(backend, threads)
                    arrays = {'a':np.arange(45, dtype='f4').reshape(9,5)[:,::-1], 'b':np.ones((5,7),'f4')}
                    expected = ((arrays['a']@arrays['b'])*2+1,)
                else:
                    graph = kernel
                    configs = (TuningConfig(Schedule(matrix_engine='sve',tile=(1,16,1),threads=threads),backend),)
                    arrays = {'x':np.arange(63,dtype='f4').reshape(9,7)[:,::-1]}
                    expected = (arrays['x']*2+1,)
                outputs = tuple(np.full_like(value,-19) for value in expected)
                before = {k:v.copy() for k,v in arrays.items()}
                result = tune_isolated(graph, arrays, configs, outputs=outputs, **self.options(name, expected))
                for k,v in arrays.items(): np.testing.assert_array_equal(v,before[k])
                np.testing.assert_array_equal(outputs[0],np.full_like(outputs[0],-19))
                self.assertEqual(result.execution['status'], 'passed')
                self.assertFalse(result.execution['caller_numa_placement_preserved'])
                self.assertFalse(list(result.directory.glob('.worker-*')))
                with NativePool(threads, compiler=self.compiler) as pool:
                    with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('AOT compiled')):
                        if composition:
                            names = result.execution['bindings']
                            bindings = {names['inputs'][k]:v for k,v in arrays.items()}
                            bindings.update(zip(names['outputs'], outputs))
                            with result.bundle.prepare(bindings, pool=pool) as call: call()
                        else:
                            loaded = result.bundle.load(**({'pool':pool} if threads > 1 else {}))
                            loaded(**arrays, outputs=outputs)
                np.testing.assert_allclose(outputs[0],expected[0],rtol=1e-5,atol=1e-5)
                print('ISOLATED_TUNING_CASE',name,flush=True)

    def test_native_infinite_loop_timeout_preserves_caller_and_cache(self):
        values, limit = np.array([0,0],dtype='i4'), np.array(1,dtype='i4')
        fn = jit(never_returns)
        bound, arrays, _ = fn._bind((values,limit),{})
        kernel, _ = fn._trace_bound(bound)
        modified = next(n.attr('name') for n in kernel.inputs if n.op == 'buffer_input')
        refs = {n:(np.array(0,'i4'),) for n in (1,2)}
        input_refs = {n:{modified:values.copy()} for n in (1,2)}
        output = np.array(-19,'i4')
        options = self.options('timeout', refs)
        options.update(max_seconds=15, input_reference=input_refs, outputs=(output,))
        before = sorted(str(p) for p in self.compiler.cache.rglob('*'))
        with self.assertRaises(IsolatedTuningTimeout) as caught:
            tune_isolated(kernel, arrays, (TuningConfig(Schedule(),'c'),), **options)
        report = caught.exception.report
        self.assertEqual(report['progress']['phase'],'initial-check')
        self.assertEqual(report['progress']['candidate'],0)
        np.testing.assert_array_equal(values,[0,0])
        self.assertEqual(output,-19)
        self.assertEqual(before,sorted(str(p) for p in self.compiler.cache.rglob('*')))
        self.assertFalse(list((self.root/'timeout').glob('.worker-*')))
        self.assertFalse((self.root/'timeout/bundle').exists())
        x = input_tensor('x',(7,))
        value = np.arange(7,dtype='f4')
        recovery = tune_isolated(Kernel('recovered',x+1),{'x':value},(TuningConfig(Schedule(),'c'),),
                                **self.options('after-timeout',(value+1,)))
        np.testing.assert_array_equal(recovery.bundle.load()(x=value)[0],value+1)

    def test_wrong_reference_aborts_without_publication_or_writes(self):
        x = input_tensor('x',(7,))
        values = np.arange(7,dtype='f4')
        with self.assertRaises(IsolatedTuningError) as caught:
            tune_isolated(Kernel('wrong_reference',x+1),{'x':values},(TuningConfig(Schedule(),'c'),),
                          **self.options('wrong',(np.zeros(7,'f4'),)))
        self.assertIn('AssertionError',caught.exception.report['error'])
        np.testing.assert_array_equal(values,np.arange(7,dtype='f4'))
        self.assertFalse((self.root/'wrong/bundle').exists())
        self.assertFalse(list((self.root/'wrong').glob('.worker-*')))
