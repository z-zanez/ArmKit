"""Owner-local packed domains through prepared, bundled and native entries."""
from contextlib import ExitStack
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Buffer, CpuTopology, ExecutionResources, FunctionBundle, bfloat16_dtype, jit, load_block, program_id, store_block
from aks.grid_shared_domain import common_axes
from aks.grid_shared_launch import compile_shared_grid
from aks.grid_shared_packing import SharedGridPacking, lower
from aks.resources import compilation_resources
from aks.pool import NativePool
from aks.runtime import Compiler
from aks.testing import guarded_copy, guarded_empty


def projection(x: Buffer, weights: Buffer, output: Buffer, steps, dtype):
    group, first = program_id(1), program_id(0) * 16
    width = x.shape[2]
    value = load_block(x, (group, first, 0), (1, 16, width)).reshape(16, width)
    for step in range(steps):
        weight = load_block(weights, (group, step, 0, 0), (1, 1, width, width)).reshape(width, width)
        if dtype == 'i8':
            operand = value.cast(dtype, rounding='nearest_even', saturate=True)
        else:
            operand = value.cast(dtype)
        value = (operand @ weight).cast('f32') * .125
    store_block(output, (group, first, 0), value.reshape(1, 16, width))


class DomainPolicyTests(unittest.TestCase):
    def test_common_domains_follow_worker_count(self):
        reads = [SimpleNamespace(axes=(0, 2)), SimpleNamespace(axes=(2, 0))]
        self.assertEqual(common_axes((16, 3, 8), reads, 32), (0, 2))
        self.assertEqual(common_axes((16, 3, 8), reads, 64), (0, 2))
        self.assertEqual(common_axes((16, 3, 8), reads, 65), ())
        self.assertEqual(common_axes((16, 3, 8), reads + [SimpleNamespace(axes=(1,))], 1), ())
        self.assertEqual(common_axes((2**30, 3, 8), reads, 32), ())


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class DomainNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'owner-domain'
        cls.root.mkdir(parents=True, exist_ok=True)
        cls.compiler = Compiler(cache_dir=cls.root/'cache')
        cls.pool = NativePool(4, cpus=CpuTopology.host().select(4, policy='single-numa'), compiler=cls.compiler)

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()

    def build(self, backend, dtype, *, cache_bytes=None):
        rng = np.random.default_rng(311812)
        storage = {'f32': 'f4', 'bf16': bfloat16_dtype(), 'f16': 'f2', 'i8': 'i1'}[dtype]
        x = guarded_copy(rng.normal(0, .3, (32, 139, 31)).astype('f4'))
        data = rng.integers(-2, 3, (32, 4, 31, 31)) if dtype == 'i8' else rng.normal(0, .1, (32, 4, 31, 31))
        w = guarded_copy(data.astype(storage))
        out = guarded_empty(x.array.shape, 'f4')
        resources = (ExecutionResources(self.pool.target, len(self.pool.cpus), cache_bytes)
                     if cache_bytes is not None else None)
        fn = jit(projection, compiler=self.compiler, pool=self.pool, backend=backend, resources=resources)
        self.addCleanup(fn.close)
        args = (x.array, w.array, out.array, 4, dtype)
        ordinary = replace(fn[(9, 32)].compile(*args), _shared=None)
        with compilation_resources(fn.resources):
            plan = lower(ordinary.kernel, ordinary.core.schedule, self.pool.target, ordinary.grid, domain_workers=4)
        self.assertEqual(plan.domain_axes, (1,))
        compiled = compile_shared_grid(ordinary, _plan=plan)
        return ordinary, compiled, args, (x, w, out)

    def test_prepared_backends_types_tails_and_new_inputs(self):
        for backend in ('c', 'llvm'):
            for dtype in ('f32', 'bf16', 'f16', 'i8'):
                with self.subTest(backend=backend, dtype=dtype), ExitStack() as stack:
                    ordinary, compiled, args, guards = self.build(backend, dtype)
                    scratch = guarded_empty(compiled.workspace_bytes + 4, 'u1')
                    baseline = stack.enter_context(ordinary.prepare(*args))
                    with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('prepare compiled code')):
                        call = stack.enter_context(compiled.prepare(*args, workspace=scratch.array[4:]))
                    for _ in range(2):
                        baseline(); expected = args[2].copy(); args[2].fill(np.nan)
                        call()
                        np.testing.assert_array_equal(expected.view('u4'), args[2].view('u4'))
                        args[0][...] *= -.5
                        args[1][...] = -args[1]
                    for guard in (*guards, scratch): guard.check()

    def test_bundle_compiler_free_replay_and_tampering(self):
        import json
        for backend, dtype in (('c', 'bf16'), ('llvm', 'bf16'), ('llvm', 'f32')):
            ordinary, compiled, args, _ = self.build(backend, dtype)
            with ordinary.prepare(*args) as call: call()
            expected = args[2].copy()
            path = compiled.export(self.root/f'bundle-{backend}-{dtype}')
            with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('bundle compiled code')):
                bundle = FunctionBundle(path)
                self.assertEqual(bundle._shared_plan.domain_axes, compiled._shared.lowering.domain_axes)
                self.assertEqual(bundle._shared_plan.resources(4), compiled._shared.lowering.resources(4))
                with bundle.load(pool=self.pool) as loaded:
                    args[2].fill(np.nan)
                    loaded(*args)
                    np.testing.assert_array_equal(args[2].view('u4'), expected.view('u4'))
            manifest = Path(path)/'function.json'
            original = manifest.read_text()
            data = json.loads(original)
            data['shared_grid']['layout']['domain_axes'] = [0]
            try:
                manifest.write_text(json.dumps(data))
                with self.assertRaises(ValueError): FunctionBundle(path)
            finally:
                manifest.write_text(original)

    def test_native_tensor_fresh_binding(self):
        import torch
        from aks.torch_native import NativeTorchRuntime
        runtime = NativeTorchRuntime(compiler=self.compiler)
        for backend in ('c', 'llvm'):
            for dtype in ('f32', 'bf16'):
                ordinary, compiled, args, _ = self.build(backend, dtype)
                entry = runtime.bind(compiled)
                for replay in range(2):
                    with ordinary.prepare(*args) as baseline: baseline()
                    expected = args[2].copy()
                    arrays = [torch.from_numpy(a.copy()) if a.dtype.name != 'bfloat16' else
                              torch.from_numpy(a.view('u2').copy()).view(torch.bfloat16) for a in args[:3]]
                    _, bindings, _ = compiled.function._bind((*arrays, *args[3:]), {})
                    raw = torch.full((compiled.workspace_bytes + 128,), 173, dtype=torch.uint8)
                    arrays[2].fill_(float('nan'))
                    entry(tuple(bindings[name] for name in compiled.input_names), raw[8:8+compiled.workspace_bytes])
                    np.testing.assert_array_equal(arrays[2].numpy().view('u4'), expected.view('u4'))
                    self.assertTrue(torch.all(raw[:8] == 173))
                    self.assertTrue(torch.all(raw[8+compiled.workspace_bytes:] == 173))
                    args[0][...] *= -.5
                    args[1][...] = -args[1]
                if backend == 'llvm' and dtype == 'bf16':
                    path = compiled.export(self.root/'tensor-bundle')
                    with FunctionBundle(path).load(pool=self.pool) as loaded, patch.object(
                            Compiler, '_build_artifact', side_effect=AssertionError('loaded entry compiled code')):
                        op = loaded.register_torch('aks_owner_domain::loaded', native_runtime=runtime, native_dispatch=True)
                        arrays[2].fill_(float('nan'))
                        op(*(bindings[name] for name in compiled.input_names))
                        np.testing.assert_array_equal(arrays[2].numpy().view('u4'), expected.view('u4'))

    def test_declined_local_plan_retains_global_preparation(self):
        from aks.grid_shared_compile import select_shared_grid
        ordinary, _, _, _ = self.build('llvm', 'bf16', cache_bytes=64)
        def reject_local(*args, **kwargs):
            if kwargs.get('domain_workers'):
                raise NotImplementedError('unsupported owner layout')
            return lower(*args, **kwargs)
        # The fixture changes lowering behavior, so discard its preceding choice.
        ordinary.function._shared_grid_plans.clear()
        with patch('aks.grid_shared_compile.lower', side_effect=reject_local) as lowering:
            result = select_shared_grid(ordinary)
        self.assertTrue(any(call.kwargs.get('domain_workers') == 4 for call in lowering.call_args_list))
        self.assertTrue(any('domain_workers' not in call.kwargs for call in lowering.call_args_list))
        self.assertIsNotNone(result._shared)
        self.assertEqual(result._shared.lowering.domain_axes, ())

    def test_native_attention_domain_with_bfloat_capability(self):
        import torch
        from aks.torch_native import NativeTorchRuntime
        from examples.source_block_attention import attention
        torch.manual_seed(311859)
        runtime = NativeTorchRuntime(compiler=self.compiler)
        for backend in ('c', 'llvm'):
            with jit(attention, compiler=self.compiler, pool=self.pool, backend=backend) as fn:
                data = [(torch.randn(16, 129, 31)*.3).to(torch.bfloat16) for _ in range(3)]
                out = torch.empty(16, 129, 31)
                ordinary = replace(fn[(5, 16)].compile(*data, out, query_rows=32, key_rows=64), _shared=None)
                with compilation_resources(fn.resources):
                    plan = lower(ordinary.kernel, ordinary.core.schedule, self.pool.target, ordinary.grid, domain_workers=4)
                self.assertEqual(plan.domain_axes, (1,))
                compiled = compile_shared_grid(ordinary, _plan=plan)
                self.assertIn('sve-bf16', compiled._shared.binaries[-1].metadata['metadata']['target']['features'])
                entry = runtime.bind(compiled)
                raw = torch.full((compiled.workspace_bytes+128,), 173, dtype=torch.uint8)
                for replay in range(2):
                    with ordinary.prepare(*data, out, query_rows=32, key_rows=64) as baseline: baseline()
                    expected = out.clone()
                    out.fill_(float('nan'))
                    _, bindings, _ = fn._bind((*data, out), dict(query_rows=32, key_rows=64))
                    entry(tuple(bindings[name] for name in compiled.input_names), raw[8:8+compiled.workspace_bytes])
                    self.assertTrue(torch.equal(out, expected))
                    self.assertTrue(torch.all(raw[:8] == 173))
                    self.assertTrue(torch.all(raw[8+compiled.workspace_bytes:] == 173))
                    data[0].neg_()

    def test_adapter_coordinates_compact_offsets_and_errors(self):
        import ctypes as C
        import itertools
        import math
        from aks.grid_launch import _GridPointer, _GridStage
        from aks.grid_shared_domain import compile_domain
        from aks.pool import _Task
        signature = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p),
                               C.POINTER(C.c_int64), C.c_void_p)
        for grid, common, layouts in (
                ((5, 7), (1,), [((7, 3), (1, -1)), ((7, 2), (1, -1))]),
                ((3, 5, 7), (0,), [((3, 7, 2), (0, 2, -1)), ((3, 5), (0, 1))]),
                ((3, 5, 7), (0, 2), [((3, 7, 2), (0, 2, -1)), ((7, 3), (2, 0))]),
                ((5,), (0,), [((5, 3), (0, -1))])):
            reads = [SimpleNamespace(grid=shape, axes=tuple(a for a in axes if a >= 0),
                       iteration=-1 in axes, base=i*4096, bytes=64) for i, (shape, axes) in enumerate(layouts)]
            plan = SharedGridPacking(grid=grid, domain_axes=common, domain_bytes=8192, private_stride=8256, shared_bytes=0,
                reads=reads, preparations=[SimpleNamespace(kernel=SimpleNamespace(inputs=(None,)*(len(s)+1), outputs=(None,))) for s, _ in layouts],
                computation=SimpleNamespace(kernel=SimpleNamespace(inputs=(None,)*(len(grid)+1), outputs=(None,))))
            binary = compile_domain(plan, self.compiler)
            stages, keep, events = [], [], []
            ordered = [*layouts, (grid, tuple(range(len(grid))))]
            for index, (shape, axes) in enumerate(ordered):
                compute = index == len(layouts)
                def callback(inputs, outputs, strides, scratch, index=index, shape=shape, compute=compute):
                    coords = tuple(C.cast(inputs[i], C.POINTER(C.c_int32))[0] for i in range(len(shape)))
                    events.append((index, coords, inputs[len(shape)], outputs[0], scratch,
                                   inputs[len(shape)+1] if compute else None))
                    return 91 if fail_after and len(events) == fail_after else 0
                native = signature(callback)
                incoming = (C.c_void_p*(len(shape)+1+int(compute)))(*([0]*len(shape)),
                    0x100000+index*4096, *([0] if compute else []))
                rules = (_GridPointer*len(incoming))(*[_GridPointer(0, i) for i in range(len(shape))],
                    _GridPointer(8, -1), *([_GridPointer(0, -1)] if compute else []))
                outgoing, output_rules = (C.c_void_p*1)(0x200000+index*4096), (_GridPointer*1)(_GridPointer(4, -1))
                task = _Task(C.cast(native, C.c_void_p), incoming, outgoing, None, None)
                stages.append(_GridStage(task, rules, len(incoming), output_rules, 1, 64, None, 0))
                keep.extend((native, incoming, rules, outgoing, output_rules))
            table = (_GridStage*len(stages))(*stages)
            for number, values in enumerate(itertools.product(*(range(grid[a]) for a in common))):
                fixed, expected = dict(zip(common, values)), []
                for index, (shape, axes) in enumerate(ordered):
                    for coords in itertools.product(*((fixed[a],) if a in common else range(n) for n, a in zip(shape, axes))):
                        linear, compact = 0, 0
                        for c, n, a in zip(coords, shape, axes):
                            linear = linear*n+c
                            if a not in common: compact = compact*n+c
                        compute = index == len(layouts)
                        expected.append((index, coords, 0x100000+index*4096+8*linear,
                            0x200000+index*4096+4*linear,
                            0x400000+(8192 if compute else index*4096+64*compact),
                            0x400000 if compute else None))
                coordinate = C.c_int32(number)
                inputs = (C.c_void_p*2)(C.addressof(table), C.addressof(coordinate))
                for fail_after in (0, 1, len(expected)):
                    events.clear()
                    self.assertEqual(binary._call(inputs, None, None, 0x400000), 91 if fail_after else 0)
                    self.assertEqual(events, expected[:fail_after] if fail_after else expected)


if __name__ == '__main__':
    unittest.main()
