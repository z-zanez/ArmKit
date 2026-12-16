"""Scheduled native Tensor integration for complete shared-packing launches."""
from concurrent.futures import ThreadPoolExecutor
import copy
import ctypes
import importlib.util
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import numpy.testing
from aks import Kernel, OperatorBundle, Schedule, export_bundle, input_tensor
from aks.pool import NativePool, _Stage, _Result
from aks.runtime import Compiler
from test_preparation import matrix

_names = itertools.count()


def inputs_for(graph):
    import torch
    rng = np.random.default_rng(971)
    result = {}
    for node in graph.inputs:
        data = rng.integers(-3, 4, size=node.shape).astype('f4')
        if node.attr('name') in ('sa', 'sb'): data = data * .125 + .5
        value = torch.tensor(data, dtype={'f32': torch.float32, 'i8': torch.int8,
            'f16': torch.float16, 'bf16': torch.bfloat16}[node.dtype.value])
        storage = torch.empty((*node.shape[:-1], node.shape[-1]*2), dtype=value.dtype)
        view = storage[..., ::2]
        view.copy_(value)
        result[node.attr('name')] = view
    return result


def reference(graph, inputs):
    return graph.interpret(**{n.attr('name'): inputs[n.attr('name')].float().numpy().astype(n.dtype.numpy_name)
                              for n in graph.inputs})[0].astype('f4')


@unittest.skipUnless(importlib.util.find_spec('torch') and os.environ.get('AKS_TORCH_TESTS') == '1',
                     'requires scheduled Torch/native validation')
class SharedTensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from aks.torch_native import NativeTorchRuntime
        cls.torch = torch
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'shared-tensor'
        cls.root.mkdir(parents=True, exist_ok=True)
        cls.compiler = Compiler(cache_dir=cls.root / 'cache')
        cls.pool = NativePool(4, compiler=cls.compiler)
        cls.runtime = NativeTorchRuntime(compiler=cls.compiler)
        cls.runtime.export(cls.root / 'runtime')
        cls.records = []
        cls.attempts = 0

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()
        cls.temp.cleanup()

    def register(self, executable, *, dispatch=False, grad_gate=False):
        from aks.torch import register_executable
        return register_executable('shared_tensor_test::op_' + str(next(_names)), executable,
            native_runtime=self.runtime, native_dispatch=dispatch, native_grad_gate=grad_gate)

    def case(self, dtype, axis, backend, *, scaled=False, shape=(33, 65, 19), sve=False):
        torch = self.torch
        if sve:
            x = input_tensor('x', (33, 17))
            graph = Kernel('sve_tensor', (x.cumsum(1) * .5).cumsum(1))
        else:
            graph = matrix(dtype, shape=shape, block=(16, 16, 7) if scaled else None, epilogue=scaled)
        schedule = Schedule(matrix_engine='sve' if sve else 'sme', threads=4, task_rows=16,
            task_axis=axis, shared_packing=True, output_layout='strided', workspace_reuse=True,
            tile=(1, 16, 1) if sve else (16, 32, 32),
            bf16_mode='sme-standard' if dtype == 'bf16' else 'strict',
            task_policy=('static', 'dynamic')[axis])
        index = type(self).attempts
        type(self).attempts += 1
        executable = self.compiler.build(graph, backend=backend, schedule=schedule, pool=self.pool)
        bundle = export_bundle(executable, self.root / ('bundle-' + str(index)))
        arrays = inputs_for(graph)
        values = tuple(arrays[n.attr('name')] for n in graph.inputs)
        raw = torch.full((executable.workspace_bytes + 128,), 0xA5, dtype=torch.uint8)
        scratch = raw[64:-64]
        entry = self.runtime.bind(executable)
        calls = [('entry', lambda: entry(values, scratch))]
        for name, dispatch, gate in (('custom', False, False), ('dispatch', True, False), ('grad-gate', True, True)):
            op = self.register(executable, dispatch=dispatch, grad_gate=gate)
            calls.append((name, lambda op=op: op(*values)))
        mutation = 0
        for name, call in calls:
            for iteration in range(2):
                # Change one input at a time so operand sign changes cannot cancel.
                values[mutation % len(values)].neg_()
                mutation += 1
                expected = reference(graph, arrays)
                scratch.fill_(0xCD)
                actual = call()[0]
                np.testing.assert_allclose(actual.float().numpy(), expected, rtol=2e-5, atol=2e-5)
                self.assertTrue(bool((raw[:64] == 0xA5).all()))
                self.assertTrue(bool((raw[-64:] == 0xA5).all()))
        with self.assertRaises(ValueError): entry(values, raw[1:])
        with self.assertRaises(ValueError): entry(values[:-1], scratch)
        self.assertEqual(self.pool._borrowed, 0)
        self.records.append(dict(dtype=dtype, axis=axis, backend=backend, scaled=scaled, shape=list(shape),
            sve=sve, kernel=graph.to_dict(), schedule=schedule.to_dict(), bundle=bundle.name,
            modes=[n for n, _ in calls], replays_per_mode=2, guards_checked=True))
        (self.root / 'cases.json').write_text(json.dumps(self.records, indent=2))

    def test_a_types_axes_scales_and_empty(self):
        for backend in ('c', 'llvm'):
            for dtype in ('f32', 'i8', 'f16', 'bf16'):
                for axis in (0, 1):
                    with self.subTest(dtype=dtype, axis=axis, backend=backend):
                        self.case(dtype, axis, backend)
            for axis in (0, 1): self.case('i8', axis, backend, scaled=True)
            for shape in ((0, 9, 7), (7, 0, 9), (7, 9, 0)):
                self.case('i8', 0, backend, shape=shape)
            self.case('f32', 0, backend, sve=True)

    def test_b_failure_recovery_invalid_plans_and_lifetimes(self):
        torch = self.torch
        graph = matrix('i8', shape=(17, 9, 5))
        arrays = inputs_for(graph)
        values = tuple(arrays[n.attr('name')] for n in graph.inputs)
        prototype = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)
        for policy in ('static', 'dynamic', 'caller'):
            schedule = Schedule(matrix_engine='sme', threads=4, task_rows=16, shared_packing=True,
                                task_policy=policy)
            with NativePool(4, compiler=self.compiler) as pool:
                executable = self.compiler.build(graph, schedule=schedule, pool=pool)
                callbacks, saved = [], []
                state = dict(fail=True, consumers=0)
                for child in executable.artifact_children:
                    original = child._call
                    role = child.metadata['metadata']['preparation_stage']['role']
                    def observe(*args, original=original, role=role):
                        if role == 'prepare' and state['fail']: return 23
                        if role == 'compute': state['consumers'] += 1
                        return original(*args)
                    callback = prototype(observe)
                    callbacks.append(callback)
                    saved.append(original)
                    child._call = callback
                try:
                    op = self.register(executable, dispatch=True, grad_gate=True)
                    with self.assertRaisesRegex(RuntimeError, 'task_status=23'): op(*values)
                    self.assertEqual(state['consumers'], 0)
                    self.assertEqual(pool._borrowed, 0)
                    state['fail'] = False
                    expected = reference(graph, arrays)
                    np.testing.assert_allclose(op(*values)[0].float().numpy(), expected)
                    self.assertEqual(state['consumers'], len(executable.children))
                finally:
                    for child, original in zip(executable.artifact_children, saved): child._call = original
                plain = self.register(executable, dispatch=True)
                def worker(i):
                    local = {k: v.clone() for k, v in arrays.items()}
                    local['a'].fill_(i)
                    result = plain(*(local[n.attr('name')] for n in graph.inputs))[0]
                    np.testing.assert_allclose(result.float().numpy(), reference(graph, local))
                with ThreadPoolExecutor(max_workers=3) as clients: list(clients.map(worker, range(3)))
            with self.assertRaisesRegex(RuntimeError, 'closed'): plain(*values)
        executable = self.compiler.build(graph, schedule=schedule, pool=self.pool)
        specs = []
        original_make = self.runtime._module.make_entry
        def capture(spec, owner):
            specs.append(copy.deepcopy(spec))
            return original_make(spec, owner)
        with patch.object(self.runtime._module, 'make_entry', side_effect=capture):
            self.runtime.bind(executable)
        for change in (lambda d: d.update(stages=[]), lambda d: d.update(stages=[-1, 1]),
                       lambda d: d.update(stages=[len(d['tasks'])+1]),
                       lambda d: d.update(stages=[0]), lambda d: d.update(run=d['run_stages']),
                       lambda d: d.update(run_stages=0)):
            data = copy.deepcopy(specs[0]); change(data)
            with self.assertRaises(ValueError): original_make(data, executable)
        no_work = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_Stage),
                                  ctypes.c_uint64, ctypes.POINTER(_Result))(lambda *_: 0)
        data = copy.deepcopy(specs[0]); data['run_stages'] = ctypes.cast(no_work, ctypes.c_void_p).value
        capsule = original_make(data, executable)
        scratch = torch.empty(executable.workspace_bytes, dtype=torch.uint8)
        with self.assertRaisesRegex(RuntimeError, 'incomplete'):
            self.runtime._module.call(capsule, values, scratch)
        (self.root / 'lifetime.json').write_text(json.dumps(dict(status='passed', policies=3,
            failure_barrier=True, recovery=True, concurrent_calls=9, closed_pool=True,
            invalid_plans=6, incomplete_completion=True)))

    def test_c_shared_forward_and_registered_backward(self):
        torch = self.torch
        a, b = input_tensor('a', (17, 9)), input_tensor('b', (9, 5))
        graph = Kernel('shared_autograd', a @ b)
        for backend in ('c', 'llvm'):
            executable = self.compiler.build(graph, backend=backend, pool=self.pool,
                schedule=Schedule(matrix_engine='sme', threads=4, task_rows=16, shared_packing=True))
            op = self.register(executable, dispatch=True, grad_gate=True)
            def setup(ctx, inputs, output): ctx.save_for_backward(*inputs[0])
            def backward(ctx, gradients):
                x, y = ctx.saved_tensors
                return [gradients[0] @ y.T, x.T @ gradients[0]]
            op.register_autograd(backward, setup_context=setup)
            x, y = torch.randn(17, 9, requires_grad=True), torch.randn(9, 5, requires_grad=True)
            result = op(x, y)[0]
            torch.testing.assert_close(result, x @ y, rtol=3e-5, atol=3e-5)
            result.sum().backward()
            torch.testing.assert_close(x.grad, torch.ones_like(result) @ y.detach().T)
            torch.testing.assert_close(y.grad, x.detach().T @ torch.ones_like(result))
        (self.root / 'autograd.json').write_text(json.dumps(dict(status='passed', backends=['c', 'llvm'],
            registered_backward=True, automatic_differentiation=False)))

    def test_z_fresh_process_deployment(self):
        self.assertEqual(len(self.records), 28)
        hidden = self.compiler.cache.with_name('cache-unavailable')
        self.compiler.cache.rename(hidden)
        try:
            result = subprocess.run([sys.executable, str(Path(__file__).with_name('shared_tensor_probe.py')),
                str(self.root)], capture_output=True, text=True, timeout=300,
                env={**os.environ, 'AKS_CC': '/unavailable/compiler', 'AKS_CACHE_DIR': '/unavailable/cache'})
        finally:
            hidden.rename(self.compiler.cache)
        (self.root / 'fresh-process.log').write_text(result.stdout + result.stderr)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('SHARED_TENSOR_AOT_PASS 28', result.stdout)
