"""Native reference contracts, Python integration, and scheduled C++ execution."""
from contextlib import ExitStack
import ctypes
import importlib.util
import itertools
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, atomic_add, atomic_load, input_tensor, kernel
from aks.access import input_accesses
from aks.lowering import lower
from aks.pool import _Result, _Task
from aks.runtime import Compiler
from aks.source_memory import buffer_input
from aks.torch_native import NativeTorchRuntime
from test_atomic_memory import CC, HAVE_LLVM, NATIVE, host_function
from test_memory_access import internal_executable, memory_kernel


_names = itertools.count()
HAS_TORCH = importlib.util.find_spec('torch') is not None


def name(): return f'aks_mutable_native_test::op_{next(_names)}'


@kernel
def checked_update(values, allowed):
    old = atomic_add(values, 0, 1.0)
    assert allowed, 'after first update'
    return old, atomic_load(values, 0)


@kernel
def add_delta(values, delta):
    return atomic_add(values, 0, delta[0])


@kernel
def read_delta(values, delta):
    return atomic_load(values, 0) + delta[0]


def recording_runtime():
    runtime = NativeTorchRuntime.__new__(NativeTorchRuntime)
    runtime._pid = os.getpid()
    layout = lambda t: [ctypes.sizeof(t), *[getattr(t, n).offset for n, _ in t._fields_]]
    runtime._module = SimpleNamespace(pool_layout=lambda: layout(_Task) + layout(_Result),
        make_entry=lambda spec, owner: SimpleNamespace(spec=spec, owner=owner))
    return runtime


class NativeReferenceContractTests(unittest.TestCase):
    def test_reference_flags_views_and_legacy_inputs(self):
        callback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_void_p, ctypes.c_void_p)(lambda *args: 0)
        runtime = recording_runtime()
        for operation, expected in (('load', (True, False)), ('store', (False, True)), ('add', (True, True))):
            exe = internal_executable(memory_kernel(operation), callback)
            bound = runtime.bind(exe)
            row, = bound.capsule.spec['inputs']
            self.assertEqual((row['reference'], row['read'], row['write']), (True, *expected))
            self.assertEqual(bound.capsule.spec['tasks'][0]['inputs'],
                             [dict(root=0, shape=[3], origin=[0], strides=[[1]])])
        x = input_tensor('x', (3,))
        entry = runtime.bind(internal_executable(Kernel('pure', x+1), callback))
        self.assertEqual(entry.capsule.spec['inputs'], [dict(dtype='f32', shape=[3])])
        for function, write in ((add_delta, True), (read_delta, False)):
            graph = function.trace(buffer_input('values', (3,), 'f32'), input_tensor('delta', (3,)))
            entry = runtime.bind(internal_executable(graph, callback))
            rows = dict(zip((n.attr('name') for n in graph.inputs), entry.capsule.spec['inputs']))
            self.assertEqual(rows['values'], dict(dtype='f32', shape=[3], reference=True, read=True, write=write))
            self.assertEqual(rows['delta'], dict(dtype='f32', shape=[3]))

    def test_forged_access_metadata_rejected_before_capsule(self):
        runtime = recording_runtime()
        exe = internal_executable(memory_kernel())
        exe.metadata['metadata'].pop('input_access')
        with patch.object(runtime._module, 'make_entry', side_effect=AssertionError('created')):
            with self.assertRaisesRegex(ValueError, 'access contract'): runtime.bind(exe)

    def test_direct_and_registered_call_version_responsibility(self):
        runtime = recording_runtime()
        callback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_void_p, ctypes.c_void_p)(lambda *args: 0)
        entry = runtime.bind(internal_executable(memory_kernel(), callback))
        calls = []
        runtime._module.call = lambda *args: calls.append(args)
        entry(('values',), 'scratch')
        entry(('values',), 'scratch', _track_mutation=False)
        self.assertEqual(len(calls[0]), 3)
        self.assertEqual(calls[1][-1], False)
        with patch.object(os, 'getpid', return_value=runtime._pid+1):
            with self.assertRaisesRegex(RuntimeError, 'child process'): entry((), None)


@unittest.skipUnless(HAS_TORCH and ((CC and HAVE_LLVM) or NATIVE), 'PyTorch and host C/LLVM required')
class NativeMutablePythonIntegrationTests(unittest.TestCase):
    """Real Torch dispatcher and generated kernels; C++ adapter is simulated."""

    def setUp(self):
        import torch
        self.torch = torch
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.runtime = recording_runtime()
        self.calls = []

        def call(capsule, tensors, workspace, track=True):
            # Check Python registration/version responsibility without claiming
            # this emulates the native adapter's guards or native dispatch cost.
            self.calls.append(track)
            exe = capsule.owner
            arrays = {n.attr('name'): t.detach().numpy() for n, t in zip(exe.kernel.inputs, tensors)}
            outputs = [torch.empty(n.shape, dtype={"i32": torch.int32, "f32": torch.float32}[n.dtype.value])
                       for n in exe.kernel.outputs]
            if track:
                torch.autograd.graph.increment_version([t for t, r in zip(tensors, input_accesses(exe.kernel)) if r.write])
            exe.prepare(**arrays, outputs=tuple(t.numpy() for t in outputs))()
            return outputs
        self.runtime._module.call = call

    def executable(self, graph, backend):
        function = self.stack.enter_context(host_function(lower(graph), backend))
        return internal_executable(graph, function)

    def test_custom_op_native_entry_versions_failure_and_saved_tensors(self):
        from aks.torch import register_executable
        torch = self.torch
        graph = checked_update.trace(buffer_input('values', (3,), 'f32'), input_tensor('allowed', (), 'bool'))
        for backend in ('c', 'llvm'):
            op = register_executable(name(), self.executable(graph, backend), native_runtime=self.runtime)
            values = torch.tensor([5., 6., 7.])
            valid, invalid = torch.tensor(True), torch.tensor(False)
            version = values._version
            old, new = op(values, valid)
            self.assertEqual((float(old), float(new), values._version-version), (5., 6., 1))
            weight = torch.ones(3, requires_grad=True)
            loss = (weight*values).sum()
            version = values._version
            with self.assertRaises(RuntimeError): op(values, invalid)
            self.assertEqual((float(values[0]), values._version-version), (7., 1))
            with self.assertRaisesRegex(RuntimeError, 'modified by an inplace'): loss.backward()
            self.assertEqual(float(op(values, valid)[1]), 8.)
        self.assertTrue(self.calls and not any(self.calls))

    def test_native_registration_schema_and_fixed_outputs(self):
        from aks.torch import register_executable
        torch = self.torch
        libraries = []
        def register_dispatch(qualified, resolver, pool, limit, initial):
            namespace, operation = qualified.split('::')
            lib = torch.library.Library(namespace, 'IMPL', 'CPU')
            def cpu(inputs):
                capsule = initial if initial is not None else resolver(inputs)
                outputs = self.runtime._module.call(capsule, inputs, torch.empty(0, dtype=torch.uint8))
                return outputs[0] if len(outputs) == 1 else tuple(outputs)
            lib.impl(operation, cpu)
            libraries.append(lib)
            return lib
        self.runtime._module.register_dispatch = register_dispatch
        self.runtime._module.dispatch_workspace_bytes = lambda handle: 0
        for graph in (memory_kernel(), checked_update.trace(buffer_input('values', (3,), 'f32'),
                                                           input_tensor('allowed', (), 'bool'))):
            op = register_executable(name(), self.executable(graph, 'c'), native_runtime=self.runtime, native_dispatch=True)
            self.assertIn('Tensor(a!)[]', str(op.torch_op._schema))
            self.assertNotIn('-> Tensor[]', str(op.torch_op._schema))
            if len(graph.inputs) == 1: args = (torch.tensor([5, 6, 7], dtype=torch.int32),)
            else: args = (torch.tensor([5., 6., 7.]), torch.tensor(True))
            before = args[0]._version
            outputs = op(*args)
            self.assertEqual(len(outputs), len(graph.outputs))
            self.assertEqual(args[0]._version, before+1)
            self.assertEqual(float(args[0][0]), 6.)
            compiled = torch.compile(lambda *xs: op(*xs), backend='aot_eager', fullgraph=True)
            self.assertEqual(float(compiled(*args)[0]), 6.)
            self.assertEqual(float(args[0][0]), 7.)
            torch.library.opcheck(op.torch_op, (list(args),))
            if len(graph.inputs) == 2:
                version = args[0]._version
                with self.assertRaises(RuntimeError): op(args[0], torch.tensor(False))
                self.assertEqual((float(args[0][0]), args[0]._version-version), (8., 1))
            with self.assertRaisesRegex(NotImplementedError, 'functional kernel'): op.register_autograd(lambda *a: None)
        self.assertTrue(all(self.calls))

    def test_functional_grad_gate_rejects_mutation_before_registration(self):
        from aks.torch import register_executable
        exe = self.executable(memory_kernel(), 'c')
        with self.assertRaisesRegex(ValueError, 'functional kernel'):
            register_executable(name(), exe, native_runtime=self.runtime, native_dispatch=True, native_grad_gate=True)


@unittest.skipUnless(HAS_TORCH and sys.platform.startswith('linux') and os.environ.get('AKS_TORCH_TESTS') == '1',
                     'scheduled native PyTorch C++ runtime required')
class NativeMutableTensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.temp = tempfile.TemporaryDirectory()
        cls.compiler = Compiler(cache_dir=Path(cls.temp.name) / 'kernels')
        cls.runtime = NativeTorchRuntime(compiler=cls.compiler)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_raw_registered_and_dispatch_versions_and_partial_failure(self):
        from aks.torch import register_executable
        torch = self.torch
        graph = checked_update.trace(buffer_input('values', (3,), 'f32'), input_tensor('allowed', (), 'bool'))
        for backend in ('c', 'llvm'):
            exe = self.compiler.build(graph, schedule=Schedule(), backend=backend)
            entry = self.runtime.bind(exe)
            calls = [lambda values, allowed: entry((values, allowed), torch.empty(exe.workspace_bytes, dtype=torch.uint8))]
            calls += [register_executable(name(), exe, native_runtime=self.runtime, native_dispatch=dispatch)
                      for dispatch in (False, True)]
            for call in calls:
                values = torch.tensor([5., 6., 7.])
                version = values._version
                self.assertEqual(tuple(float(x) for x in call(values, torch.tensor(True))), (5., 6.))
                self.assertEqual(values._version, version+1)
                weight = torch.ones(3, requires_grad=True)
                loss = (weight*values).sum()
                version = values._version
                with self.assertRaises(RuntimeError): call(values, torch.tensor(False))
                self.assertEqual((float(values[0]), values._version-version), (7., 1))
                with self.assertRaisesRegex(RuntimeError, 'modified by an inplace'): loss.backward()
                self.assertEqual(float(call(values, torch.tensor(True))[1]), 8.)

    def test_guards_contiguity_aliases_gradients_and_readonly_references(self):
        torch = self.torch
        ref = buffer_input('values', (3,), 'f32')
        graph = checked_update.trace(ref, input_tensor('allowed', (), 'bool'))
        exe = self.compiler.build(graph, schedule=Schedule())
        entry = self.runtime.bind(exe)
        scratch = torch.empty(exe.workspace_bytes, dtype=torch.uint8)
        values = torch.tensor([5., 6., 7.])
        for args, work in (((torch.zeros(6)[::2], torch.tensor(True)), scratch),
                           ((values, torch.tensor(True)), values.view(torch.uint8)),
                           ((values.clone().requires_grad_(), torch.tensor(True)), scratch)):
            before = args[0]._version
            with self.assertRaises(ValueError): entry(args, work)
            self.assertEqual(args[0]._version, before)
        values.requires_grad_()
        with torch.no_grad(): entry((values, torch.tensor(True)), scratch)
        self.assertEqual(float(values[0]), 6.)
        read_graph = memory_kernel('load')
        reader = self.runtime.bind(self.compiler.build(read_graph, schedule=Schedule()))
        integers = torch.tensor([5, 6, 7], dtype=torch.int32)
        version = integers._version
        self.assertEqual(int(reader((integers,), torch.empty(0, dtype=torch.uint8))[0]), 5)
        self.assertEqual(integers._version, version)
        with torch.inference_mode():
            inferred = torch.tensor([5., 6., 7.])
            self.assertEqual(float(entry((inferred, torch.tensor(True)), scratch)[1]), 6.)
        with self.assertRaisesRegex(ValueError, 'inference_mode'):
            entry((inferred, torch.tensor(True)), scratch)
        self.assertEqual(float(inferred[0]), 6.)
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(values, torch.ones_like(values))
            before = values._version
            with self.assertRaisesRegex(ValueError, 'forward-mode'):
                entry((dual, torch.tensor(True)), scratch)
            self.assertEqual(values._version, before)

    def test_reference_alias_rejected_before_any_mutation(self):
        torch = self.torch
        ref, delta = buffer_input('values', (3,), 'f32'), input_tensor('delta', (3,))
        for function in (add_delta, read_delta):
            graph = function.trace(ref, delta)
            exe = self.compiler.build(graph, schedule=Schedule())
            entry = self.runtime.bind(exe)
            scratch = torch.empty(exe.workspace_bytes, dtype=torch.uint8)
            storage = torch.tensor([5., 6., 7., 8.])
            rows = {'values': storage[:3], 'delta': storage[1:]}
            args = tuple(rows[n.attr('name')] for n in graph.inputs)
            version = storage._version
            with self.assertRaisesRegex(ValueError, 'alias'):
                entry(args, scratch)
            self.assertEqual(storage._version, version)
            torch.testing.assert_close(storage, torch.tensor([5., 6., 7., 8.]))
            rows['delta'] = rows['delta'].clone()
            args = tuple(rows[n.attr('name')] for n in graph.inputs)
            delta_version = rows['delta']._version
            entry(args, scratch)
            self.assertEqual(rows['delta']._version, delta_version)

    def test_export_reload_in_fresh_process_without_compiler(self):
        from aks import export_bundle
        graph = checked_update.trace(buffer_input('values', (3,), 'f32'), input_tensor('allowed', (), 'bool'))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.runtime.export(root / 'runtime')
            for backend in ('c', 'llvm'):
                exe = self.compiler.build(graph, schedule=Schedule(), backend=backend)
                export_bundle(exe, root / backend)
                script = '''import sys, torch
from unittest.mock import patch
from aks import OperatorBundle
from aks.torch import register_executable
from aks.torch_native import NativeTorchRuntime
with patch('aks.runtime.Compiler.__init__', side_effect=AssertionError('compiler forbidden')), patch('subprocess.run', side_effect=AssertionError('subprocess forbidden')):
    runtime = NativeTorchRuntime.load(sys.argv[1])
    exe = OperatorBundle(sys.argv[2]).load()
    for dispatch in (False, True):
        op = register_executable('aks_mutable_aot::loaded_' + str(dispatch), exe, native_runtime=runtime, native_dispatch=dispatch)
        x = torch.tensor([5., 6., 7.])
        version = x._version
        assert tuple(float(t) for t in op(x, torch.tensor(True))) == (5., 6.)
        assert x._version == version + 1
        try:
            op(x, torch.tensor(False))
        except RuntimeError:
            pass
        else:
            raise AssertionError('missing runtime assertion')
        assert float(x[0]) == 7. and x._version == version + 2
        assert float(op(x, torch.tensor(True))[1]) == 8.
print('MUTABLE_NATIVE_AOT_PASS')
'''
                result = subprocess.run([sys.executable, '-c', script, str(root / 'runtime'), str(root / backend)],
                                        capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('MUTABLE_NATIVE_AOT_PASS', result.stdout)

    def test_native_dispatch_fixed_output_capture_and_no_python_warm_path(self):
        from aks.torch import register_executable
        torch = self.torch
        for graph in (memory_kernel(), checked_update.trace(buffer_input('values', (3,), 'f32'),
                                                           input_tensor('allowed', (), 'bool'))):
            exe = self.compiler.build(graph, schedule=Schedule())
            op = register_executable(name(), exe, native_runtime=self.runtime, native_dispatch=True)
            values = torch.tensor([5, 6, 7], dtype=torch.int32) if len(graph.inputs) == 1 else torch.tensor([5., 6., 7.])
            args = (values,) if len(graph.inputs) == 1 else (values, torch.tensor(True))
            with patch.object(op, '_native_prepare', side_effect=AssertionError('Python prepare')):
                with patch.object(op, '_execute', side_effect=AssertionError('Python execute')):
                    self.assertEqual(float(op(*args)[0]), 5.)
            compiled = torch.compile(lambda *xs: op(*xs), backend='aot_eager', fullgraph=True)
            self.assertEqual(float(compiled(*args)[0]), 6.)
            self.assertEqual(float(values[0]), 7.)
            torch.library.opcheck(op.torch_op, (list(args),))


if __name__ == '__main__': unittest.main()
