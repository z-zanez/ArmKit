"""Compiler-free source calling conventions over retained guarded GEMV plans."""
from contextlib import ExitStack
import inspect
import json
import os
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

import numpy as np
import numpy.testing

from aks.function_bundle import FunctionBundle
from aks.jit import CompiledFunction
from aks.plan_choice import StrideChoice
from aks.plan_choice_bundle import ChoiceBundle
from aks.runtime import Compiler, file_hash


class Producer:
    def __init__(self, array): self.array = array
    def __dlpack_device__(self): return (1, 0)
    def __dlpack__(self): return self.array.__dlpack__()


def inputs(k, m, layout):
    if layout == 'F': a = np.empty((m, k), 'f4').T
    elif layout == 'negative_k': a = np.empty((k, m), 'f4')[::-1]
    elif layout == 'negative_output': a = np.empty((k, m), 'f4')[:, ::-1]
    elif layout == 'strided': a = np.empty((k, m * 2), 'f4')[:, ::2]
    else: a = np.empty((k, m), 'f4')
    x = np.empty((k, 1), 'f4')
    if layout == 'negative_k': x = x[::-1]
    if layout == 'strided': x = np.empty((2*k, 1), 'f4')[::2]
    # Exact, small integers avoid BLAS or numerical-reference compiler use.
    a[...] = (np.arange(k)[:, None] + np.arange(m)[None, :]) % 7 - 3
    x[...] = (np.arange(k) % 3 - 1).reshape(k, 1)
    expected = np.sum(a.astype('f8') * x.astype('f8'), axis=0).astype('f4').reshape(m, 1)
    return a, x, expected


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled LX2')
class ChoiceFunctionTests(unittest.TestCase):
    def test_retained_source_roundtrip_and_frameworks(self):
        import torch
        from aks import CpuTopology
        from aks.dlpack import DLPackRuntime
        from aks.pool import NativePool
        retained = Path(os.environ['AKS_CHOICE_FUNCTION_FIXTURES'])
        signatures = Path(os.environ['AKS_CHOICE_SOURCE_FIXTURES'])
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'functions'
        root.mkdir(parents=True)
        cpus = CpuTopology.host().select(32, policy='single-numa')
        os.sched_setaffinity(0, cpus)
        torch.set_num_threads(1)
        # Only the framework bridge may build; all numerical kernels are reused.
        adapter = DLPackRuntime(compiler=Compiler(cache_dir=root/'adapter-cache'))
        rows, retained_hashes = [], {}
        with ExitStack() as forbidden:
            for name in ('aks.source_tuning.tune_source', 'aks.auto_schedule.tune',
                         'aks.auto_schedule.tune_cached', 'aks.tuning.tune',
                         'aks.native_timing.NativeTimer.measure', 'subprocess.run',
                         'aks.runtime.Compiler.build', 'aks.runtime.Compiler.compile'):
                forbidden.enter_context(patch(name, side_effect=AssertionError('unexpected compilation/profiling: '+name)))
            for backend in ('llvm', 'c'):
                for mode in ('strict', 'fast'):
                    for k, m in ((1024, 1024), (513, 1025), (1280, 768)):
                        key = f'{backend}-{mode}-{k}x{m}'
                        prior = ChoiceBundle(retained/key)
                        original = FunctionBundle(signatures/f'{backend}-{mode}/{k}x{m}-T/baseline')
                        for path in (retained/key/'choice.json', original.directory/'function.json'):
                            retained_hashes[str(path)] = file_hash(path)
                        with prior.create_pool(cpus=cpus) as pool, original.load(pool=pool) as owner:
                            choice = prior.load(pool=pool)
                            compiled = CompiledFunction(owner._compiled.function, choice,
                                original.argument_schema, original.output_schema, choice.schedule, backend)
                            self.assertEqual(compiled.stage_schedules, tuple(b.schedule for b in choice.branches))
                            self.assertEqual(compiled.input_names, owner.input_names)
                            self.assertTrue(compiled.get_kernel_source().strip())
                            destination = compiled.export(root/key)
                            moved = root/(key+'-moved')
                            destination.rename(moved)
                            with patch('ctypes.CDLL', side_effect=AssertionError('inspection loaded code')):
                                bundle = FunctionBundle(moved)
                            self.assertEqual(bundle.manifest['version'], 6)
                            self.assertEqual(bundle.manifest['kind'], 'choice')
                            self.assertIsNone(bundle.manifest['dlpack'])
                            self.assertEqual(bundle.native.selector, prior.selector)
                            self.assertEqual(bundle.signature, original.signature)
                            with patch.object(NativePool, '_from_library', side_effect=AssertionError('opened pool over budget')):
                                with self.assertRaisesRegex(ValueError, 'memory budget'):
                                    bundle.load(cpus=cpus, max_internal_bytes=choice.workspace_bytes-1)
                            with bundle.load(pool=pool) as loaded:
                                self.assertFalse(loaded._owned)
                                self.assertIs(loaded._pool, pool)
                                self.assertEqual(inspect.signature(loaded), original.signature)
                                reexport = loaded._compiled.export(root/(key+'-reexport'))
                                self.assertEqual(FunctionBundle(reexport).native.selector, prior.selector)
                                for layout in ('C', 'F', 'negative_k', 'negative_output', 'strided'):
                                    a, x, expected = inputs(k, m, layout)
                                    selected = 0 if layout == 'C' else 1
                                    for handle in (compiled, loaded):
                                        output = np.full((m, 1), np.nan, 'f4')
                                        with handle.prepare(a, x, outputs=output) as call:
                                            wrapped = call.prepared if hasattr(call, 'prepared') else call
                                            executable = loaded._compiled.executable if handle is loaded else choice
                                            self.assertIs(wrapped.native_call.executable, executable.branches[selected])
                                            with patch.object(StrideChoice, 'select', side_effect=AssertionError('replay selected')):
                                                for multiplier in (1, -1):
                                                    a *= multiplier
                                                    np.testing.assert_array_equal(call(), expected*multiplier)
                                            a *= -1
                                    # Same fixed shape is called repeatedly with different physical layouts.
                                    np.testing.assert_array_equal(loaded(a, x), expected)
                                    if layout in ('C', 'F', 'strided'):
                                        ta, tx = torch.from_numpy(a), torch.from_numpy(x)
                                        with loaded.prepare(ta, tx) as call:
                                            native = call.prepared.native_call.native
                                            self.assertIs(native.executable, loaded._compiled.executable.branches[selected])
                                            np.testing.assert_array_equal(call().numpy(), expected)
                                    owned_a, owned_x = adapter.from_buffer(a), adapter.from_buffer(x)
                                    with loaded.prepare(owned_a, owned_x) as call:
                                        native = call.prepared.native_call.native
                                        self.assertIs(native.executable, loaded._compiled.executable.branches[selected])
                                        np.testing.assert_array_equal(call().numpy(), expected)
                                    if layout == 'C' and k == m:
                                        with loaded.prepare(a, x) as call:
                                            old = a.strides
                                            a.strides = old[::-1]
                                            with self.assertRaisesRegex(ValueError, 'metadata changed'): call()
                                            with loaded.prepare(a, x) as fresh:
                                                self.assertIs(fresh.prepared.native_call.executable,
                                                              loaded._compiled.executable.branches[1])
                                            a.strides = old
                                            np.testing.assert_array_equal(call(), expected)
                                    rows.append(dict(key=key, layout=layout, selected=selected,
                                        numpy=True, dlpack=True, torch=layout in ('C', 'F', 'strided')))
                                # Export after adopting a DLPack runtime must keep the choice version.
                                with loaded.prepare(owned_a, owned_x) as call:
                                    with self.assertRaisesRegex(ValueError, 'specialization'):
                                        loaded(a[:1], x)
                                    with patch('aks.function_bundle.os.getpid', return_value=-1):
                                        with self.assertRaisesRegex(RuntimeError, 'fork'): call()
                                with_dlpack = loaded._compiled.export(root/(key+'-dlpack'))
                                data = FunctionBundle(with_dlpack)
                                self.assertEqual(data.manifest['version'], 6)
                                self.assertIsNotNone(data.manifest['dlpack'])
                                with data.load(pool=pool) as offline:
                                    np.testing.assert_array_equal(offline(Producer(a), Producer(x)).numpy(), expected)
                                orphan = loaded.prepare(a, x)
                            with self.assertRaisesRegex(RuntimeError, 'closed'): orphan()
                            orphan.close()
                            # Closing a borrowed function must not close the caller's pool.
                            with pool._borrow(): pass
                        with bundle.load(cpus=cpus) as owned:
                            self.assertTrue(owned._owned)
                            self.assertEqual(len(owned._pool.cpus), prior.workers)
                            np.testing.assert_array_equal(owned(a, x), expected)
                            self.assertTrue(owned._compiled.get_kernel_source().strip())
                        self.assertTrue(owned._closed)
                        with self.assertRaisesRegex(RuntimeError, 'closed'):
                            with owned._pool._borrow(): pass
                        # Both branches must authenticate, including an unselected fallback.
                        # Never truncate a library mapped by this process: even a
                        # closed pool can leave its ELF finalizer registered.
                        damaged = root/(key+'-corruption')
                        shutil.copytree(moved, damaged)
                        inspected = FunctionBundle(damaged)
                        for index in (0, 1):
                            branch = inspected.native.branches[index]
                            entry = next(iter(branch.manifest['libraries'].values()))
                            path = branch.directory/entry['library']
                            saved = path.read_bytes()
                            try:
                                path.write_bytes(saved+b'changed')
                                with patch('ctypes.CDLL', side_effect=AssertionError('loaded corrupted choice')):
                                    with self.assertRaises(ValueError): inspected.load(cpus=cpus)
                            finally: path.write_bytes(saved)
                        manifest = moved/'function.json'
                        saved = manifest.read_text()
                        for update in ({'version': 1}, {'kind': 'operator'}, {'version': 2}, {'version': 7}):
                            try:
                                manifest.write_text(json.dumps(dict(json.loads(saved), **update)))
                                with self.assertRaises(ValueError): FunctionBundle(moved)
                            finally: manifest.write_text(saved)
        self.assertEqual(len(rows), 60)
        for path, digest in retained_hashes.items(): self.assertEqual(file_hash(path), digest)
        (root/'report.json').write_text(json.dumps(dict(status='passed', rows=rows,
            cpus=list(cpus), retained=retained_hashes, numerical_compilation=False,
            profiling=False, owned_pool_loads=12, dlpack_exports=12), indent=2)+'\n')
        print('CHOICE_SOURCE_FUNCTION_PASS 60 layouts, 12 owned pools and DLPack exports', flush=True)


if __name__ == '__main__': unittest.main(verbosity=2)
