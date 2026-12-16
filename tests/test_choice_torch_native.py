"""Native Tensor layout choices reuse retained numerical exports, not a tuner."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import copy
import ctypes
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

import numpy as np

from aks import CpuTopology
from aks.plan_choice import ChoiceExecutable, StrideChoice
from aks.plan_choice_bundle import ChoiceBundle
from aks.runtime import Compiler, file_hash
from test_choice_function_bundle import inputs


_names = itertools.count()


@unittest.skipUnless(os.environ.get('AKS_TORCH_TESTS') == '1', 'requires scheduled LX2/PyTorch')
class NativeChoiceTensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from aks.torch_native import NativeTorchRuntime
        cls.torch = torch
        cls.root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'choice-tensor'
        cls.root.mkdir(parents=True)
        cls.compiler = Compiler(cache_dir=cls.root/'cache')
        cls.runtime = NativeTorchRuntime(compiler=cls.compiler)
        cls.cpus = CpuTopology.host().select(32, policy='single-numa')
        os.sched_setaffinity(0, cls.cpus)
        torch.set_num_threads(1)
        cls.fixtures = Path(os.environ['AKS_CHOICE_FUNCTION_FIXTURES'])

    def bundle(self, key='llvm-strict-1024x1024'):
        return ChoiceBundle(self.fixtures/key)

    def register(self, choice, mode):
        from aks.torch import register_executable
        return register_executable(f'aks_choice_tensor::op_{next(_names)}', choice,
            native_runtime=None if mode == 'python' else self.runtime,
            native_dispatch=mode in ('dispatch', 'grad_gate'), native_grad_gate=mode == 'grad_gate')

    def instrument(self, choice):
        from aks.parallel import ParallelExecutable
        counts, failures, callbacks, branches = [0, 0], [False, False], [], []
        for index, branch in enumerate(choice.branches):
            children = []
            for child in branch.children:
                clone, original = copy.copy(child), child._call
                prototype = ctypes.CFUNCTYPE(ctypes.c_int, *original.argtypes)
                def invoke(*args, index=index, original=original):
                    counts[index] += 1
                    return 117 + index if failures[index] else original(*args)
                callback = prototype(invoke)
                callbacks.append(callback)
                clone._call = callback
                children.append(clone)
            branches.append(ParallelExecutable(branch.kernel, branch.plan, tuple(children),
                                                branch.pool, branch.schedule))
        return ChoiceExecutable(choice.selector, branches), counts, failures, callbacks

    def no_build_or_profile(self):
        stack = ExitStack()
        for name in ('aks.runtime.Compiler.build', 'aks.runtime.Compiler.compile',
                     'aks.source_tuning.tune_source', 'aks.auto_schedule.tune',
                     'aks.auto_schedule.tune_cached', 'aks.native_timing.NativeTimer.measure', 'subprocess.run'):
            stack.enter_context(patch(name, side_effect=AssertionError('unexpected build/profile: '+name)))
        return stack

    def test_retained_matrix_and_actual_native_branch(self):
        torch, rows = self.torch, []
        with self.no_build_or_profile():
            for backend in ('llvm', 'c'):
                for mode in ('strict', 'fast'):
                    for k, m in ((1024, 1024), (513, 1025), (1280, 768)):
                        key = f'{backend}-{mode}-{k}x{m}'
                        bundle = self.bundle(key)
                        with bundle.create_pool(cpus=self.cpus) as pool:
                            raw = bundle.load(pool=pool)
                            choice, counts, failures, callbacks = self.instrument(raw)
                            entry = self.runtime.bind(choice)
                            registrations = {kind: self.register(choice, kind)
                                             for kind in ('python', 'native', 'dispatch', 'grad_gate')}
                            scratch = torch.empty(choice.workspace_bytes, dtype=torch.uint8)
                            thread_count = len(list(Path('/proc/self/task').iterdir()))
                            for layout in ('C', 'F', 'strided'):
                                a, x, expected = inputs(k, m, layout)
                                tensors = torch.from_numpy(a), torch.from_numpy(x)
                                selected = 0 if layout == 'C' else 1
                                paths = {'entry': lambda: entry(tensors, scratch)}
                                paths.update({kind: lambda op=op: op(*tensors) for kind, op in registrations.items()})
                                for kind, call in paths.items():
                                    counts[:] = [0, 0]
                                    with ExitStack() as guard:
                                        if kind != 'python':
                                            guard.enter_context(patch.object(StrideChoice, 'select',
                                                side_effect=AssertionError('native call selected in Python')))
                                            guard.enter_context(patch.object(ChoiceExecutable, 'prepare_launch',
                                                side_effect=AssertionError('native call prepared in Python')))
                                        if kind in ('dispatch', 'grad_gate'):
                                            guard.enter_context(patch.object(registrations[kind], '_native_prepare',
                                                side_effect=AssertionError('warm native dispatcher resolved again')))
                                        result = call()[0]
                                    np.testing.assert_array_equal(result.numpy(), expected)
                                    self.assertEqual(counts[selected], len(choice.branches[selected].plan.tasks))
                                    self.assertEqual(counts[1-selected], 0)
                                    # Warm cached entries must reselect on every physical layout.
                                    rows.append(dict(key=key, layout=layout, entry=kind, selected=selected,
                                        task_calls=list(counts), tasks=len(choice.branches[selected].plan.tasks)))
                                failures[selected] = True
                                with self.assertRaisesRegex(RuntimeError, f'task_status={117+selected}'):
                                    registrations['dispatch'](*tensors)
                                failures[selected] = False
                                np.testing.assert_array_equal(registrations['dispatch'](*tensors)[0].numpy(), expected)
                                a *= -1
                                np.testing.assert_array_equal(registrations['grad_gate'](*tensors)[0].numpy(), -expected)
                                self.assertEqual(registrations['dispatch'].cache_info()['specializations'], 1)
                            self.assertEqual(len(list(Path('/proc/self/task').iterdir())), thread_count)
                            for bad in ((tensors[0].double(), tensors[1]), (tensors[0][:1], tensors[1]),
                                        (torch._neg_view(tensors[0]), tensors[1]), (tensors[0],)):
                                with self.assertRaises((ValueError, RuntimeError)): entry(bad, scratch)
                            with self.assertRaises(ValueError): entry(tensors, scratch[:0])
                            with self.assertRaises((ValueError, RuntimeError)): entry(tensors, tensors[0].view(torch.uint8))
                            with self.assertRaises(ValueError): entry(tensors, torch.empty(choice.workspace_bytes+4, dtype=torch.uint8)[1:])
                        for op in registrations.values():
                            with self.assertRaises(RuntimeError): op(*tensors)
                        with self.assertRaises(RuntimeError): entry(tensors, scratch)
        self.assertEqual(len(rows), 180)
        (self.root/'matrix.json').write_text(json.dumps(dict(rows=rows,
            numerical_compilation=False, profiling=False, default_policy_enabled=False), indent=2)+'\n')
        print('CHOICE_NATIVE_TENSOR_MATRIX_PASS 180 calls, actual branch callbacks, 12 shared pools', flush=True)

    def test_invalid_native_selector_contracts(self):
        bundle = self.bundle()
        with bundle.create_pool(cpus=self.cpus) as pool:
            choice = bundle.load(pool=pool)
            entries = tuple(self.runtime.bind(branch) for branch in choice.branches)
            capsules = tuple(entry.capsule for entry in entries)
            pointers = tuple(ctypes.cast(getattr(pool._handle, name), ctypes.c_void_p).value
                             for name in ('aks_pool_view_create', 'aks_pool_destroy'))
            original = choice.selector.to_dict()
            invalid = [dict(original, version=True), dict(original, version=2), dict(original, extra=0),
                dict(original, input_ranks=[1, 3]), dict(original, guards=[]),
                dict(original, guards=[[]]), dict(original, guards=[[[4, 1]]]),
                dict(original, guards=[[[True, 1]]]), dict(original, guards=[[[0, 1], [0, 2]]]),
                dict(original, guards=[[[0, 1 << 64]]]), dict(original, guards=[[[0, 1]]]*16)]
            for selector in invalid:
                with self.subTest(selector=selector), self.assertRaises((ValueError, TypeError, RuntimeError, OverflowError)):
                    self.runtime._module.make_choice(capsules, selector, pool._pointer.value, entries, *pointers)
            for plans, pointer in ((capsules[:1], pool._pointer.value), (capsules, 0), ((None, capsules[1]), pool._pointer.value)):
                with self.assertRaises((ValueError, TypeError, RuntimeError)):
                    self.runtime._module.make_choice(plans, original, pointer, entries, *pointers)
            entry = self.runtime.bind(choice)
            with self.assertRaises(ValueError):
                self.runtime._module.make_choice((entry.capsule, capsules[1]), original, pool._pointer.value, entries, *pointers)
        print('CHOICE_NATIVE_TENSOR_INVALID_PASS 15 malformed choices', flush=True)

    def test_autograd_views_vector_state_and_lifetime(self):
        torch = self.torch
        bundle = self.bundle('llvm-strict-513x1025')
        with bundle.create_pool(cpus=self.cpus) as pool:
            choice = bundle.load(pool=pool)
            op = self.register(choice, 'grad_gate')
            def setup(ctx, inputs, output): ctx.save_for_backward(*inputs[0])
            def backward(ctx, gradients):
                a, x = ctx.saved_tensors
                g = gradients[0]
                return [x @ g.T, a @ g]
            op.register_autograd(backward, setup_context=setup)
            a, x, expected = inputs(513, 1025, 'C')
            a, x = torch.from_numpy(a), torch.from_numpy(x)
            self.assertEqual(op(torch.empty_like(a, device='meta'), torch.empty_like(x, device='meta'))[0].shape, (1025, 1))
            x.requires_grad_(True)
            op(a, x)[0].sum().backward()
            torch.testing.assert_close(x.grad, a.sum(dim=1, keepdim=True), rtol=0, atol=0)
            x.requires_grad_(False)
            for context in (torch.no_grad, torch.inference_mode):
                with context(): np.testing.assert_array_equal(op(a, x)[0].numpy(), expected)
            libc = ctypes.CDLL(None)
            libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong]*4
            previous = libc.prctl(51, 0, 0, 0, 0)
            try:
                self.assertGreaterEqual(libc.prctl(50, 16 if previous & 65535 != 16 else 32, 0, 0, 0), 0)
                with self.assertRaisesRegex((ValueError, RuntimeError), 'vector length'): op(a, x)
            finally: libc.prctl(50, previous, 0, 0, 0)
            pid = os.fork()
            if pid == 0:
                try: op(a, x)
                except RuntimeError: os._exit(0)
                os._exit(1)
            self.assertEqual(os.waitpid(pid, 0)[1], 0)
            acquired, proceed = threading.Event(), threading.Event()
            original = pool._acquire_borrow
            def hold():
                original()
                acquired.set()
                if not proceed.wait(15): raise RuntimeError('test synchronization timeout')
            with patch.object(pool, '_acquire_borrow', hold), ThreadPoolExecutor(max_workers=2) as workers:
                call = workers.submit(op, a, x)
                self.assertTrue(acquired.wait(15))
                close = workers.submit(pool.close)
                self.assertFalse(close.done())
                proceed.set()
                np.testing.assert_array_equal(call.result(30)[0].numpy(), expected)
                close.result(30)
            with self.assertRaises(RuntimeError): op(a, x)
        print('CHOICE_NATIVE_TENSOR_LIFETIME_PASS autograd, fake, views, fork, close waits', flush=True)

    def test_bound_choice_owns_budget_views_under_root(self):
        torch = self.torch
        bundle = self.bundle()
        for kind in ('entry', 'dispatch', 'grad_gate'):
            with bundle.create_pool(cpus=self.cpus) as pool:
                choice = bundle.load(pool=pool)
                view = choice.branches[0].pool
                a, x, expected = inputs(1024, 1024, 'C')
                tensors = torch.from_numpy(a), torch.from_numpy(x)
                entry = self.runtime.bind(choice)
                scratch = torch.empty(choice.workspace_bytes, dtype=torch.uint8)
                op = (lambda *args: entry(args, scratch)) if kind == 'entry' else self.register(choice, kind)
                threads = len(list(Path('/proc/self/task').iterdir()))
                # Binding owns separate native budget handles, not another team.
                # Closing a source's private Python view cannot free those handles.
                view.close()
                with patch.object(view, '_acquire_borrow', side_effect=AssertionError('per-call view borrowing')):
                    np.testing.assert_array_equal(op(*tensors)[0].numpy(), expected)
                self.assertEqual(threads, len(list(Path('/proc/self/task').iterdir())))
                a, x, expected = inputs(1024, 1024, 'F')
                np.testing.assert_array_equal(op(torch.from_numpy(a), torch.from_numpy(x))[0].numpy(), expected)
                pool.close()
                with self.assertRaisesRegex(RuntimeError, 'closed'): op(*tensors)
        print('CHOICE_VIEW_LIFETIME_PASS three entry modes, owned views, shared threads, root closure', flush=True)

    def test_fresh_process_compiler_free_source_registration(self):
        self.runtime.export(self.root/'runtime')
        # The prior source-function suite exported the same immutable numerical branches.
        source = Path(os.environ['AKS_CHOICE_SOURCE_EXPORTS'])/'llvm-strict-513x1025-moved'
        script = '''import sys, torch, numpy as np
from unittest.mock import patch
from aks import FunctionBundle, CpuTopology
from aks.torch_native import NativeTorchRuntime
with patch('aks.runtime.Compiler.__init__',side_effect=AssertionError('compiler forbidden')), patch('subprocess.run',side_effect=AssertionError('subprocess forbidden')):
    runtime=NativeTorchRuntime.load(sys.argv[1])
    with FunctionBundle(sys.argv[2]).load(cpus=CpuTopology.host().select(32,policy='single-numa')) as loaded:
        op=loaded.register_torch('aks_choice_fresh::loaded',native_runtime=runtime,native_dispatch=True,native_grad_gate=True)
        for a in (torch.ones(513,1025),torch.ones(1025,513).T,torch.ones(513,2050)[:,::2]):
            x=torch.ones(513,1)
            torch.testing.assert_close(op(a,x)[0],torch.full((1025,1),513.),rtol=0,atol=0)
    try: op(a,x)
    except RuntimeError: pass
    else: raise AssertionError('closed owner pool accepted')
print('CHOICE_NATIVE_TENSOR_FRESH_PASS')
'''
        result = subprocess.run([sys.executable, '-X', 'faulthandler', '-c', script,
            str(self.root/'runtime'), str(source)], capture_output=True, text=True, timeout=120)
        (self.root/'fresh-process.log').write_text(result.stdout+result.stderr)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('CHOICE_NATIVE_TENSOR_FRESH_PASS', result.stdout)


if __name__ == '__main__': unittest.main(verbosity=2)
