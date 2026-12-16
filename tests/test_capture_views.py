"""Private capture forwarding preserves copy conversions, views and effects."""
from contextlib import ExitStack, nullcontext
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Buffer, constant_table, input_tensor, jit, load_block, store_block
from aks.assertions import after, assertion
from aks.ir import as_tensor
from aks.lowering import Lowerer
from aks.sve_reduction import SVEReductionLowerer
from test_capture_reuse import capture_graph, program_for


def preceding(self, parameter, source, **unused):
    storage = self.materialized.get(source)
    if storage is None or storage[1] != source.dtype.value:
        return False
    self.materialized[parameter] = storage
    return True


def previous():
    return patch.object(Lowerer, 'reuse_capture', preceding)


def snapshot_loop(a: Buffer, out: Buffer, count):
    saved = load_block(a, (0, 0), a.shape).reshape(1, a.shape[0], a.shape[1])
    value = constant_table((0.,)).broadcast_to(saved.shape)
    for i in range(count):
        store_block(a, (0, 0), saved.reshape(a.shape) * 0)
        value = value * .5 + saved.cast('f32') * .125
    store_block(out, (0, 0), value.reshape(out.shape))


def flat_snapshot(a: Buffer, out: Buffer, count):
    saved = load_block(a, (0, 0), a.shape).reshape(a.shape[0] * a.shape[1])
    value = constant_table((0.,)).broadcast_to(saved.shape)
    for i in range(count):
        store_block(a, (0, 0), saved.reshape(a.shape) * 0)
        value = value * .5 + saved.cast('f32') * .125
    store_block(out, (0, 0), value.reshape(out.shape))


def snapshot_branch(a: Buffer, out: Buffer, enabled):
    saved = load_block(a, (0, 0), a.shape).reshape(1, a.shape[0], a.shape[1])
    if enabled:
        store_block(a, (0, 0), saved.reshape(a.shape) * 0)
        value = saved.cast('f32')
    else:
        value = saved.cast('f32') * .5
    store_block(out, (0, 0), value.reshape(out.shape))


def masked_capture(a: Buffer, out: Buffer, count):
    saved = load_block(a, (0, 0), out.shape, other=.125).reshape(1, out.shape[0], out.shape[1])
    value = constant_table((0.,)).broadcast_to(saved.shape)
    for i in range(count):
        store_block(a, (0, 0), saved.reshape(out.shape) * 0)
        value = saved.cast('f32')
    store_block(out, (0, 0), value.reshape(out.shape))


class CaptureViewTests(unittest.TestCase):
    def test_storage_views_and_conversion_boundaries(self):
        for cls in (Lowerer, SVEReductionLowerer):
            driver = object.__new__(cls)
            driver.region_vectorize = cls is SVEReductionLowerer
            driver.region_values = {}
            for dtype, storage in (('f32','f32'), ('f64','f64'), ('i32','i32'),
                                   ('bf16','f32'), ('f16','f32'), ('i8','i32'), ('u8','i32'), ('bool','i32')):
                source = input_tensor('source', (17, 19), dtype)
                for view in (source, source.reshape(1,17,19), source.reshape(323), source.T):
                    parameter = input_tensor('capture', view.shape, dtype)
                    driver.materialized = {source:(64,storage)}
                    allowed = view.op != 'transpose' and dtype == storage
                    self.assertEqual(driver.reuse_capture(parameter, view), allowed)
                    if allowed: self.assertEqual(driver.materialized[parameter], (64,storage))
            source = input_tensor('x', (17,19))
            token = assertion(as_tensor(0, 'i32'), input_tensor('flag', (), 'bool'), 'capture assertion', 'test')
            parameter = input_tensor('capture', source.shape)
            driver.materialized = {source:(64,'f32')}
            self.assertFalse(driver.reuse_capture(parameter, after(token, source)))
            driver.region_values[token] = object()
            self.assertTrue(driver.reuse_capture(parameter, after(token, source)))

    def test_widened_loop_captures_keep_previous_copy_policy(self):
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        for kind in ('for', 'while'):
            for dtype in ('f16','bf16'):
                graph = capture_graph(kind, dtype=dtype)
                for rotation in (False, True):
                    with previous(): old = program_for(graph, 'sve', rotation=rotation)
                    new = program_for(graph, 'sve', rotation=rotation)
                    for emitter in (ArmCEmitter, ArmLLVMEmitter):
                        self.assertEqual(emitter().emit(new),emitter().emit(old))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 compute job required')
class NativeCaptureViewTests(unittest.TestCase):
    def test_widened_parent_state_keeps_previous_rounding(self):
        from aks import Schedule
        from aks.runtime import Compiler
        from test_capture_reuse import inputs_for
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'capture-state')
        schedule = Schedule(matrix_engine='sve', workspace_reuse=True, state_rotation=True, tile=(1,16,1))
        for backend in ('llvm','c'):
            for dtype in ('f16','bf16'):
                for kind in ('for','while','if'):
                    graph = capture_graph(kind, dtype=dtype)
                    with previous(): old = compiler.build(graph,backend=backend,schedule=schedule)
                    new = compiler.build(graph,backend=backend,schedule=schedule)
                    for steps,inner,flag in ((0,3,True),(3,0,False),(2,1,True),(3,4,False)):
                        arrays = inputs_for(graph,steps,inner,flag)
                        arrays['x'][...] = np.linspace(-3.1,4.3,19)
                        a, b = old.prepare(**arrays), new.prepare(**arrays)
                        np.testing.assert_array_equal(a()[0].view('u1'),b()[0].view('u1'))

    def test_masked_special_values_export_and_replay(self):
        from aks import bfloat16_dtype, load_function
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'capture-special'
        compiler = Compiler(cache_dir=root/'cache')
        for backend in ('llvm','c'):
            for dtype in ('f2',bfloat16_dtype()):
                paths, datasets = [], []
                count = np.array(2,'i4')
                for candidate in (False,True):
                    a, out = guarded_empty((13,17),dtype), guarded_empty((17,19),'f4')
                    a.array.fill(0)
                    with nullcontext() if candidate else previous():
                        with jit(masked_capture,compiler=compiler,backend=backend) as entry:
                            with entry.prepare(a.array,out.array,count) as call:
                                paths.append(call.export(root/f'{backend}-{dtype}-{candidate}'))
                    datasets.append((a,out))
                with patch.object(Compiler,'__init__',side_effect=AssertionError('AOT recompiled')):
                    with load_function(paths[0]) as old, load_function(paths[1]) as new:
                        for trips in (0,1,3,2):
                            count[...] = trips
                            bits = np.resize(np.array([0,0x8000,1,0x8001,0x3f80,0x7f80,0xff80,
                                0x7fc1,0x7f81,0x7c00,0xfc00,0x7e01,0x7c01],dtype='u2'),(13,17))
                            for call,(a,out) in zip((old,new),datasets):
                                a.array.view('u2')[...] = bits
                                call(a.array,out.array,count)
                                a.check(); out.check()
                            for a,b in zip(*datasets):
                                np.testing.assert_array_equal(a.array.view('u1'),b.array.view('u1'))
                            if trips:
                                np.testing.assert_array_equal(datasets[1][1].array[13:,:],.125)
                                np.testing.assert_array_equal(datasets[1][1].array[:13,17:],.125)

    def test_snapshots_and_branches_with_fresh_inputs(self):
        from aks import bfloat16_dtype
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'capture-views')
        rng = np.random.default_rng(241124)
        for backend in ('llvm','c'):
            for dtype in ('f4','f2',bfloat16_dtype(),'i1','u1'):
                for function in (snapshot_loop, flat_snapshot, snapshot_branch):
                    with ExitStack() as lifetime:
                        datasets, calls = [], []
                        control = np.array(True, '?') if function is snapshot_branch else np.array(3, 'i4')
                        for candidate in (False, True):
                            a, out = guarded_empty((17,19), dtype), guarded_empty((17,19),'f4')
                            a.array.fill(0)
                            with nullcontext() if candidate else previous():
                                entry = lifetime.enter_context(jit(function, compiler=compiler, backend=backend))
                                call = lifetime.enter_context(entry.prepare(a.array, out.array, control))
                            datasets.append((a,out))
                            calls.append(call)
                        for steps in (0,1,5,2):
                            control[...] = steps % 2 if function is snapshot_branch else steps
                            fresh = rng.integers(0,8,(17,19)).astype(dtype) if np.dtype(dtype).kind in 'iu' else rng.normal(0,.1,(17,19)).astype(dtype)
                            for call, (a,out) in zip(calls,datasets):
                                a.array[...] = fresh
                                out.array.fill(-9)
                                call()
                                a.check(); out.check()
                            for old,new in zip(*datasets):
                                np.testing.assert_array_equal(old.array,new.array)
                            wanted = fresh.astype('f8')
                            if function is snapshot_branch:
                                wanted = wanted if steps%2 else wanted*.5
                            else:
                                wanted = np.zeros_like(wanted)
                                for _ in range(steps): wanted = wanted*.5 + fresh.astype('f8')*.125
                            np.testing.assert_allclose(datasets[1][1].array,wanted,rtol=2e-6,atol=2e-7)
