"""Exact BF16 widening into FP32 SME operands, without a full cast tensor."""
import ctypes
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, bfloat16_dtype, input_tensor, jit, load_function
from aks.sme_operand_fusion import computed_operand, widen_bfloat_product
from test_auto_schedule import TARGET, offline_compiler


def widened(a,b):
    return a.cast('f32') @ b.cast('f32')


def product(a,b):
    return a @ b


def biased_product(a,b,bias):
    return (a @ b) + bias


def fused(a,b,bias):
    return (a.cast('f32') @ b.cast('f32')) + bias


def ordered_reference(a,b):
    # Scalar IR uses separate mul/add; use independent single-rounding libm FMA.
    fma=ctypes.CDLL('libm.so.6').fmaf
    fma.argtypes=[ctypes.c_float]*3
    fma.restype=ctypes.c_float
    result=np.zeros((a.shape[0],b.shape[1]),dtype='f4')
    left,right=a.astype('f4'),b.astype('f4')
    for i in range(a.shape[0]):
        for j in range(b.shape[1]):
            value=0.0
            for k in range(a.shape[1]):
                value=fma(float(left[i,k]),float(right[k,j]),value)
            result[i,j]=value
    return result


class WidenedOperandTests(unittest.TestCase):
    def test_shared_right_folds_independent_rows_only(self):
        from aks.arm import lower_sme
        from aks.sme_batch import _fold_single_rows
        schedule = Schedule(matrix_engine='sme', tile=(16, 32, 32))
        a = input_tensor('a', (3, 7, 1, 37), 'bf16')
        b = input_tensor('b', (3, 1, 37, 31), 'bf16')
        kernel = Kernel('rows', widened(a,b) * 0.25)
        plan = lower_sme(kernel, schedule, TARGET).workspace_plan
        self.assertEqual(plan['batch_rows'], 7)
        self.assertEqual(plan['batch_shape'], [3])
        other = input_tensor('v', (3, 7, 37, 31), 'bf16')
        bias = input_tensor('bias', (3, 7, 1, 31))
        for expr in (widened(a,other), widened(a,b) + bias, widened(a.transpose(0,2,1,3),b)):
            self.assertFalse(_fold_single_rows(Kernel('other', expr), schedule, TARGET))

    def test_transposed_half_views_keep_packed_layout(self):
        from aks.arm import lower_sme
        from aks.sme_operand_fusion import _pack_expression_linear
        from aks.sme_outline import stream_regions
        from aks.preparation import validate_preparations
        for dtype in ('bf16', 'f16'):
            a = input_tensor('a', (19, 37), dtype)
            b = input_tensor('b', (35, 37), dtype)
            kernel = Kernel('wide_transpose', widened(a, b.T))
            schedule = Schedule(matrix_engine='sme', tile=(32, 32, 32), pack_rhs=True)
            with patch('aks.sme_operand_fusion.pack_expression', _pack_expression_linear):
                old = lower_sme(kernel, schedule, TARGET)
            new = lower_sme(kernel, schedule, TARGET)
            self.assertEqual(new.workspace_bytes, old.workspace_bytes)
            self.assertEqual([v.layout for v in new.preparations], [v.layout for v in old.preparations])
            self.assertEqual(len(stream_regions(new)), 2)
            validate_preparations(new)

    def test_batched_chain_prepares_widened_views_inside_each_product(self):
        from aks.compiler_pipeline import plan_source
        left = input_tensor('left', (3, 5, 17), 'bf16')
        shared = input_tensor('shared', (31, 17), 'bf16')
        right = input_tensor('right', (3, 7, 31), 'bf16')
        first = left.cast('f32') @ shared.T.cast('f32')
        kernel = Kernel('batch_chain', first @ right.transpose(0, 2, 1).cast('f32'))
        for backend in ('c', 'llvm'):
            _, plan = plan_source(kernel, offline_compiler(), TARGET, backend, None,
                                  allow_host_queries=False)
            self.assertEqual([stage.kernel.outputs[0].op for stage in plan.stages],
                             ['batched_matmul', 'batched_matmul'])
            self.assertEqual([sum(node.op == 'cast' for node in stage.kernel.nodes)
                              for stage in plan.stages], [2, 1])

    def test_raw_default_preserves_schema_and_requires_fp32_sme(self):
        from aks.auto_schedule import _default_schedule
        from aks.shared_launch import shared_source_records
        compiler=offline_compiler()
        a,b=input_tensor('a',(33,17),'bf16'),input_tensor('b',(17,35),'bf16')
        kernel=Kernel('raw_bfloat',a @ b)
        original=kernel.to_json()
        target=replace(TARGET,features=tuple(f for f in TARGET.features if f!='sme-b16f32'))
        for backend in ('llvm','c'):
            schedule=_default_schedule(kernel,compiler=compiler,target=target,backend=backend)
            self.assertEqual(schedule.matrix_engine,'sme')
            self.assertEqual(schedule.bf16_mode,'strict')
            source,flags,metadata=compiler._source(kernel,backend,schedule,target)
            self.assertEqual(metadata['kernel'],kernel.to_dict(include_sources=False))
            self.assertIn('sme-f32f32',metadata['target']['features'])
            self.assertNotIn('sme-b16f32',metadata['target']['features'])
            self.assertEqual(kernel.to_json(),original)
            parallel=replace(schedule,threads=4,task_rows=16,shared_packing=True)
            compiler.inspect(kernel,backend=backend,schedule=parallel,target=target)
            stages,records=shared_source_records(compiler,kernel,backend,parallel,target)
            for _,_,stage_metadata in records:
                if stage_metadata['preparation_stage']['role']=='compute':
                    self.assertIn('sme-f32f32',stage_metadata['target']['features'])
            missing=replace(target,features=tuple(f for f in target.features if f!='sme-f32f32'))
            fallback=_default_schedule(kernel,compiler=compiler,target=missing,backend=backend)
            self.assertEqual(fallback.matrix_engine,'sve')

    def test_native_default_does_not_require_fp32_sme(self):
        from aks.auto_schedule import _default_schedule
        compiler=offline_compiler()
        target=replace(TARGET,features=tuple(f for f in TARGET.features if f!='sme-f32f32'))
        kernel=Kernel('native_bfloat',input_tensor('a',(33,17),'bf16') @
                      input_tensor('b',(17,35),'bf16'))
        for backend in ('llvm','c'):
            schedule=_default_schedule(kernel,compiler=compiler,target=target,backend=backend)
            self.assertEqual(schedule.bf16_mode,'sme-standard')
            _,_,metadata=compiler._source(kernel,backend,schedule,target)
            self.assertIn('sme-b16f32',metadata['target']['features'])
            self.assertNotIn('sme-f32f32',metadata['target']['features'])
            self.assertEqual(metadata['kernel'],kernel.to_dict(include_sources=False))

    def test_rewrite_is_bounded_and_preserves_external_inputs(self):
        a,b=input_tensor('a',(33,17),'bf16'),input_tensor('b',(17,35),'bf16')
        raw=Kernel('raw',((a @ b)+1).relu())
        converted=widen_bfloat_product(raw)
        self.assertEqual(converted.inputs,raw.inputs)
        self.assertEqual(converted.outputs[0].dtype,raw.outputs[0].dtype)
        self.assertEqual(converted.outputs[0].shape,raw.outputs[0].shape)
        self.assertEqual(sum(n.op=='cast' for n in converted.nodes),2)
        for kernel in (Kernel('computed',(a+a) @ b),
                       Kernel('already_widened',widened(a,b)),
                       Kernel('two_products',(a @ b)+(a @ b))):
            self.assertIs(widen_bfloat_product(kernel),kernel)

    def test_only_exact_direct_bf16_views_are_extended(self):
        a=input_tensor('a',(33,17),'bf16')
        for operand in (a,a.T,a[:,::-1]):
            self.assertTrue(computed_operand(operand.cast('f32')))
        for operand in (input_tensor('a',(33,17),'f64').cast('f32'),
                        input_tensor('a',(33,17),'i32').cast('f32'),
                        (a+a).cast('f32')):
            self.assertFalse(computed_operand(operand))

    def test_both_backends_lower_widening_with_fp32_mopa(self):
        from aks.shared_launch import shared_source_records
        compiler=offline_compiler()
        a=input_tensor('a',(33,17),'bf16')
        b=input_tensor('b',(17,35),'bf16')
        kernel=Kernel('widened',widened(a,b))
        schedule=Schedule(matrix_engine='sme',tile=(32,32,32))
        for backend in ('llvm','c'):
            source,flags,metadata=compiler._source(kernel,backend,schedule,TARGET)
            self.assertIn('sme-f32f32',metadata['target']['features'])
            self.assertEqual(metadata['target']['sve_bits'],TARGET.sve_bits)
            parallel=replace(schedule,threads=4,task_rows=16,shared_packing=True)
            stages,records=shared_source_records(compiler,kernel,backend,parallel,TARGET)
            self.assertTrue(stages.producers)
            for _,_,metadata in records:
                self.assertEqual(metadata['target']['sve_bits'],TARGET.sve_bits)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','requires scheduled LX2 validation')
class WidenedOperandNativeTests(unittest.TestCase):
    def test_folded_row_addresses(self):
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'folded-batch')
        rng = np.random.default_rng(541)
        schedule = Schedule(matrix_engine='sme', tile=(16, 32, 32))
        for dtype in (bfloat16_dtype(), np.float16, np.float32):
            x = rng.normal(size=(2,7,1,37)).astype(dtype)
            y = rng.normal(size=(2,1,31,37)).astype(dtype).swapaxes(-1,-2)
            for backend in ('llvm', 'c'):
                with jit(widened, compiler=compiler, backend=backend, schedule=schedule) as fn:
                    for left, right in ((x, y), (x[:,::-1], y[::-1]), (x[0], y[0,0]),
                                        (x[0,::-1,:,::-1], y[0,0,::-1])):
                        expected = np.stack([ordered_reference(u, v) for u,v in
                            zip(left.reshape(-1, 1, 37), np.broadcast_to(right, left.shape[:-2] +
                            right.shape[-2:]).reshape(-1,37,31))]).reshape(*left.shape[:-1],31)
                        np.testing.assert_array_equal(fn(left,right).view('u4'), expected.view('u4'))

    def test_batched_widened_tail_rebinds_strides(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'batch-widen')
        schedule = Schedule(matrix_engine='sme', tile=(16, 32, 32), pack_rhs=True)
        rng = np.random.default_rng(937)
        for dtype in (bfloat16_dtype(), np.float16):
            a = rng.normal(size=(2, 3, 37)).astype(dtype)
            b = rng.normal(size=(2, 35, 37)).astype(dtype).transpose(0, 2, 1)
            for backend in ('llvm', 'c'):
                with jit(widened, compiler=compiler, backend=backend, schedule=schedule) as fn:
                    exe = fn.compile(a, b)
                    out = guarded_empty((2, 3, 35), 'f4')
                    scratch = guarded_empty((exe.workspace_bytes,), 'u1')
                    for right in (b, b[::-1, :, ::-1], b[:, ::-1, :], b.copy()):
                        with exe.prepare(a, right, outputs=out.array, workspace=scratch.array) as call:
                            call()
                        expected = np.stack([ordered_reference(x,y) for x,y in zip(a,right)])
                        np.testing.assert_array_equal(out.array.view('u4'), expected.view('u4'))
                        out.check()
                        scratch.check()

    def test_discovered_pipelines_preserve_ordered_rounding(self):
        from aks import Target, plan_schedules
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'bfloat-pipeline')
        target = Target.host()
        rng = np.random.default_rng(733)
        a = np.ldexp(rng.integers(-127,128,(17,19)).astype('f4'),
                     rng.integers(-30,31,(17,19))).astype(bfloat16_dtype())
        b = np.ldexp(rng.integers(-127,128,(19,35)).astype('f4'),
                     rng.integers(-30,31,(19,35))).astype(bfloat16_dtype())
        kernel = Kernel('strict_bfloat_pipeline', input_tensor('a',a.shape,'bf16') @
                        input_tensor('b',b.shape,'bf16'))
        for backend in ('llvm','c'):
            plan = plan_schedules(kernel,compiler=compiler,target=target,backend=backend)
            pipelines = [c for c in plan.configurations if c.schedule.k_pipeline]
            self.assertTrue(pipelines)
            for config in pipelines:
                self.assertEqual(config.schedule.bf16_mode,'strict')
                with jit(product,compiler=compiler,backend=backend,schedule=config.schedule) as function:
                    for left,right in ((a,b),(a[:,::-1],b[::-1,::-1])):
                        compiled = function.compile(left,right)
                        guard = guarded_empty((17,35),'f4')
                        scratch = guarded_empty((compiled.workspace_bytes,),'u1')
                        with compiled.prepare(left,right,outputs=guard.array,workspace=scratch.array) as call:
                            for _ in range(2):
                                a[...] *= -1
                                expected = ordered_reference(left,right)
                                call()
                                np.testing.assert_array_equal(guard.array.view('u4'),expected.view('u4'))
                                guard.check(); scratch.check()

    def test_rhs_panels_keep_ordered_values_and_layouts(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'bfloat-rhs-panels'
        compiler = Compiler(cache_dir=root/'cache')
        rng = np.random.default_rng(611)
        for backend in ('llvm', 'c'):
            for layout in ('C', 'F', 'negative'):
                a = np.ldexp(rng.integers(-127,128,(33,33)).astype('f4'),
                             rng.integers(-30,31,(33,33))).astype(bfloat16_dtype())
                b = np.ldexp(rng.integers(-127,128,(33,65)).astype('f4'),
                             rng.integers(-30,31,(33,65))).astype(bfloat16_dtype())
                if layout == 'F': a, b = np.asfortranarray(a), np.asfortranarray(b)
                if layout == 'negative': a, b = a[:,::-1], b[::-1,::-1]
                schedule=Schedule(matrix_engine='sme',tile=(32,32,32),pack_rhs=True)
                with jit(product, compiler=compiler, backend=backend, schedule=schedule) as function:
                    compiled = function.compile(a,b)
                    self.assertTrue(compiled.schedule.pack_rhs)
                    output = guarded_empty((33,65), 'f4')
                    scratch = guarded_empty((compiled.workspace_bytes,), 'u1')
                    with compiled.prepare(a,b,outputs=output.array,workspace=scratch.array) as prepared:
                        for _ in range(2):
                            a[...] *= -1
                            expected = ordered_reference(a,b)
                            prepared()
                            np.testing.assert_array_equal(output.array.view('u4'), expected.view('u4'))
                            output.check(); scratch.check()
                    bundle = compiled.export(root/f'{backend}-{layout}')
                    with patch.object(Compiler, 'build', side_effect=AssertionError('recompiled')):
                        with load_function(bundle) as loaded:
                            np.testing.assert_array_equal(loaded(a,b).view('u4'), expected.view('u4'))

    def test_raw_default_parallel_and_bundle_reload(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'raw-bfloat-parallel'
        compiler=Compiler(cache_dir=root/'cache')
        a=(np.arange(257*129).reshape(257,129)%9-4).astype(bfloat16_dtype())
        b=(np.arange(129*511).reshape(129,511)%7-3).astype(bfloat16_dtype())
        with NativePool(4,cpus=CpuTopology.host().select(4,policy='single-numa'),compiler=compiler) as pool:
            for backend in ('llvm','c'):
                with jit(product,compiler=compiler,pool=pool,backend=backend) as function:
                    compiled=function.compile(a,b)
                    self.assertEqual(len(compiled.stage_schedules),1)
                    self.assertEqual(compiled.schedule.threads,4)
                    self.assertEqual(compiled.schedule.matrix_engine,'sme')
                    self.assertTrue(compiled.schedule.shared_packing)
                    output=guarded_empty((257,511),'f4')
                    workspace=guarded_empty((compiled.workspace_bytes,),'u1')
                    with compiled.prepare(a,b,outputs=output.array,workspace=workspace.array) as prepared:
                        for replay in range(2):
                            a[...] *= -1
                            expected=a.astype('f8') @ b.astype('f8')
                            prepared()
                            np.testing.assert_array_equal(output.array,expected)
                            output.check(); workspace.check()
                    bundle=compiled.export(root/backend)
                    with patch.object(Compiler,'build',side_effect=AssertionError('recompiled')):
                        with load_function(bundle,pool=pool) as loaded:
                            np.testing.assert_array_equal(loaded(a,b),expected)

    def test_raw_empty_outputs_and_batched_explicit_schedule(self):
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'raw-bfloat-empty')
        for backend in ('llvm','c'):
            for m,n,k in ((0,19,3),(17,0,3),(17,19,0)):
                a=np.ones((m,k),bfloat16_dtype())
                b=np.ones((k,n),bfloat16_dtype())
                with jit(product,compiler=compiler,backend=backend) as function:
                    np.testing.assert_array_equal(function(a,b),np.zeros((m,n),'f4'))
            a=(np.arange(2*17*3).reshape(2,17,3)%9-4).astype(bfloat16_dtype())
            b=(np.arange(2*3*19).reshape(2,3,19)%7-3).astype(bfloat16_dtype())
            for left,right in ((a,b),(a,b[0]),(np.asfortranarray(a),np.asfortranarray(b)),
                               (a[::-1,:,::-1],b[::-1,::-1,::-1])):
                with jit(product,compiler=compiler,backend=backend,
                         schedule=Schedule(matrix_engine='sme',tile=(32,32,32))) as function:
                    expected=left.astype('f8') @ right.astype('f8')
                    np.testing.assert_array_equal(function(left,right),expected)

    def test_finite_wide_exponents_match_single_rounding_reference(self):
        from aks.runtime import Compiler
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'widened-finite'
        compiler=Compiler(cache_dir=root)
        rng=np.random.default_rng(518)
        def values(shape):
            signs=rng.integers(0,2,shape,dtype='u2')<<15
            exponents=rng.integers(70,186,shape,dtype='u2')<<7
            mantissas=rng.integers(0,128,shape,dtype='u2')
            return (signs|exponents|mantissas).view(bfloat16_dtype())
        a,b=values((19,31)),values((31,21))
        expected=ordered_reference(a,b)
        for backend in ('llvm','c'):
            for operation in (widened,product):
                with jit(operation,compiler=compiler,backend=backend,
                         schedule=Schedule(matrix_engine='sme',tile=(32,32,32))) as function:
                    actual=function(a,b)
                    np.testing.assert_array_equal(actual.view('u4'),expected.view('u4'))

    def test_shared_parallel_preparation(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'widened-parallel'
        compiler=Compiler(cache_dir=root/'cache')
        cpus=CpuTopology.host().select(4,policy='single-numa')
        a=(np.arange(129*33).reshape(129,33)%9-4).astype(bfloat16_dtype())
        b=(np.arange(33*131).reshape(33,131)%7-3).astype(bfloat16_dtype())
        schedule=Schedule(matrix_engine='sme',tile=(16,32,32),threads=4,
                          task_rows=32,shared_packing=True)
        with NativePool(4,cpus=cpus,compiler=compiler) as pool:
            for backend in ('llvm','c'):
                with jit(widened,compiler=compiler,pool=pool,backend=backend,schedule=schedule) as function:
                    compiled=function.compile(a,b)
                    self.assertEqual(len(compiled.stage_schedules),1)
                    self.assertTrue(compiled.stage_schedules[0].shared_packing)
                    output=guarded_empty((129,131),'f4')
                    workspace=guarded_empty((compiled.workspace_bytes,),'u1')
                    with compiled.prepare(a,b,outputs=output.array,workspace=workspace.array) as prepared:
                        for replay in range(2):
                            a[...] *= -1
                            expected=a.astype('f8') @ b.astype('f8')
                            prepared()
                            np.testing.assert_array_equal(output.array,expected)
                            output.check(); workspace.check()
                    bundle=compiled.export(root/backend)
                    with patch.object(Compiler,'build',side_effect=AssertionError('recompiled')):
                        with load_function(bundle,pool=pool) as loaded:
                            np.testing.assert_array_equal(loaded(a,b),expected)

    def test_layouts_replay_export_and_ordered_special_values(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        dtype=bfloat16_dtype()
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'widened-operands'
        root.mkdir(parents=True,exist_ok=False)
        compiler=Compiler(cache_dir=root/'cache')
        rng=np.random.default_rng(511)
        for backend in ('llvm','c'):
            for layout in ('C','F','negative'):
                a=rng.integers(-15,16,(33,17)).astype(dtype)
                b=np.array(rng.integers(-14,15,(17,35)),dtype=dtype,order=layout if layout!='negative' else 'C')
                if layout=='negative': a,b=a[:,::-1],b[::-1,::-1]
                bias=rng.integers(-4,5,(35,)).astype('f4')
                with jit(biased_product,compiler=compiler,backend=backend) as function:
                    compiled=function.compile(a,b,bias)
                    self.assertEqual(len(compiled.stage_schedules),1)
                    self.assertEqual(compiled.stage_schedules[0].matrix_engine,'sme')
                    output=guarded_empty((33,35),'f4')
                    workspace=guarded_empty((compiled.workspace_bytes,),'u1')
                    with compiled.prepare(a,b,bias,outputs=output.array,workspace=workspace.array) as prepared:
                        for change in (1,2):
                            a[...] = rng.integers(-15,16,a.shape)
                            expected=a.astype('f8') @ b.astype('f8')+bias
                            prepared()
                            np.testing.assert_array_equal(output.array,expected)
                            output.check(); workspace.check()
                    bundle=compiled.export(root/f'{backend}-{layout}')
                    with patch.object(Compiler,'build',side_effect=AssertionError('recompiled')):
                        with load_function(bundle) as loaded:
                            np.testing.assert_array_equal(loaded(a,b,bias),expected)
            for k in (0,1,3,17):
                bits=np.array([0,0x8000,1,0x8001,0x007f,0x0080,0x3f80,0xbf80,
                               0x7f7f,0xff7f,0x7f80,0xff80,0x7fc1,0x7f81],dtype='u2')
                a=np.resize(bits,(17,k)).view(dtype)
                b=np.resize(np.roll(bits,3),(k,19)).view(dtype)
                aa,bb=input_tensor('a',a.shape,'bf16'),input_tensor('b',b.shape,'bf16')
                kernel=Kernel('ordered_widened',product(aa,bb))
                candidate=compiler.build(kernel,schedule=Schedule(matrix_engine='sme',tile=(32,32,32)),backend=backend)
                expected=ordered_reference(a,b)
                actual=candidate(a=a,b=b)[0]
                np.testing.assert_array_equal(np.isnan(actual),np.isnan(expected))
                finite=~np.isnan(expected)
                np.testing.assert_array_equal(actual.view('u4')[finite],expected.view('u4')[finite])


if __name__=='__main__': unittest.main()
