"""Explicit approximate exp contracts, serialization and native consumers."""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

from aks import Buffer, Kernel, Schedule, Target, input_tensor, load_block, store_block
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.sve_math import EXP2_FRACTION_BITS
from aks.vector_phases import walk

MODES = ('nonpositive-table', 'nonpositive-linear')


def inputs():
    boundaries = ((np.arange(-8032, 1, dtype='f8') + .5) / 64 * np.log(2)).astype('f4')
    x = np.concatenate((np.linspace(-87, 0, 200003, dtype='f4'), boundaries,
        np.nextafter(boundaries, np.float32(-np.inf)),
        np.nextafter(boundaries, np.float32(np.inf)),
        np.array([-0., -87., np.nextafter(np.float32(-87), np.float32(-np.inf)), -100, -1e30], 'f4')))
    return x[x <= 0]


def check(actual, values, mode):
    expected = np.exp(values.astype('f8'))
    ordinary = values >= -87
    error = float(np.max(np.abs(actual[ordinary] / expected[ordinary] - 1), initial=0))
    limit = .012 if mode == MODES[0] else 3e-5
    if not np.isfinite(actual).all() or (actual < 0).any() or error > limit:
        raise AssertionError((mode, error, limit))
    if np.max(np.abs(actual[~ordinary] - expected[~ordinary]), initial=0) > 1.7e-38:
        raise AssertionError('underflow floor exceeds absolute bound')
    return error


def simulate(x, mode):
    def fma(a,b,c):
        return (np.asarray(a,'f4').astype('f8') + np.asarray(b,'f4').astype('f8') * np.asarray(c,'f4').astype('f8')).astype('f4')
    x = np.maximum(x, np.float32(-87))
    z = fma(196735, x, 1.4426950408889634)
    bits = z.view('u4')
    coefficient = np.asarray(EXP2_FRACTION_BITS,'u4')[bits & 63] & 0x7fffff
    result = (coefficient | (((bits >> 6) & 255) << 23)).view('f4')
    if mode == MODES[1]:
        r = fma(x, z - np.float32(196735), -0.6931471805599453)
        result = fma(result, result, r)
    return result


class ApproximateExpTests(unittest.TestCase):
    def test_saved_shift_difference_is_not_recomputed(self):
        from types import SimpleNamespace
        from aks.approximate_exp import prepare_column
        from aks.assertions import after
        difference = input_tensor('field',(23,19)) - input_tensor('bias',())
        wrapped = after(input_tensor('token',(),'i32'), difference)
        for argument, snapshot in ((difference, difference), (wrapped, wrapped), (wrapped, difference)):
            for storage in ('materialized', 'region_values'):
                with self.subTest(storage=storage, op=argument.op, saved=snapshot.op):
                    driver = SimpleNamespace(materialized={}, region_values={},
                                             completed_capture_effect=lambda token: True)
                    getattr(driver, storage)[snapshot] = object()
                    expression = argument.exp(approximation='nonpositive-table')
                    self.assertIsNone(prepare_column(driver, expression, None, None, [], {}))

    def test_domain_and_roundtrip(self):
        x = input_tensor('x',(17,))
        self.assertEqual(x.exp().attrs, ())
        for mode in MODES:
            kernel = Kernel('approx_exp',x.exp(approximation=mode))
            self.assertEqual(kernel.to_json(),Kernel.from_json(kernel.to_json()).to_json())
            self.assertNotEqual(kernel.digest,Kernel('approx_exp',x.exp()).digest)
            data = json.loads(kernel.to_json())
            data['nodes'][-1]['attrs']['approximation'] = 'invalid'
            with self.assertRaises(ValueError): Kernel.from_json(json.dumps(data))
        with self.assertRaises(ValueError): x.exp(approximation='fast')
        for dtype in ('f16','bf16','i32'):
            with self.assertRaises(TypeError): input_tensor('x',(17,),dtype).exp(approximation=MODES[0])

    def test_approximation_boundaries(self):
        x = inputs()
        for mode in MODES: check(simulate(x,mode),x,mode)

    def test_bounded_shift_reassociation(self):
        def fma(a,b,c):
            return (np.asarray(a,'f4').astype('f8')+np.asarray(b,'f4').astype('f8')*np.asarray(c,'f4').astype('f8')).astype('f4')
        rng=np.random.default_rng(117331)
        shifts=np.concatenate((rng.uniform(-128,128,200003).astype('f4'),np.array([-128,128,0,-0.],'f4')))
        left=(shifts-rng.uniform(0,110,shifts.size).astype('f4')).astype('f4')
        x=left-shifts
        floor=shifts-np.float32(87)
        bias=fma(196735,shifts,-1.4426950408889634)
        encoded=fma(bias,np.maximum(left,floor),1.4426950408889634).view('u4')
        coefficient=np.asarray(EXP2_FRACTION_BITS,'u4')[encoded&63]&0x7fffff
        result=(coefficient|(((encoded>>6)&255)<<23)).view('f4')
        check(result,x,MODES[0])

    def test_map_group_policy_preserves_other_math(self):
        from aks.consumer_matrix_stream import map_factor
        self.assertEqual(map_factor(True,False,40,table=True),10)
        self.assertEqual(map_factor(True,False,40),4)
        self.assertEqual(map_factor(True,False,32,table=True),4)
        self.assertEqual(map_factor(True,False,22,table=True),2)
        self.assertEqual(map_factor(False,True,40,table=True),4)

    def test_vector_and_grouped_lowering(self):
        target = Target('aarch64-linux-gnu',features=('sve',),sve_bits=512)
        for shape in ((17,), (3,128)):
            for mode in MODES:
                node = input_tensor('x',shape).exp(approximation=mode)
                for width in (16,64):
                    program = lower_sve(Kernel('approx',node),Schedule(matrix_engine='sve',tile=(1,width,1)),target)
                    ops = [i.op for i in walk(program.body)]
                    self.assertIn('arm_fexpa',ops)
                    self.assertNotIn('arm_scale',ops)
                    for emitter in (VectorCEmitter,VectorLLVMEmitter): emitter().emit(program)

    def test_normal_dsl_activates_bfloat_stream(self):
        from aks import Buffer, TensorType, jit, load_block, store_block
        from aks.arm_pipeline import planned_arm_program
        from aks import consumer_bfloat_stream
        def mapped(x: Buffer,w: Buffer,out: Buffer):
            right = load_block(w,(0,0),w.shape)
            source = load_block(x,(0,0),x.shape)
            value = (source-source.max(0,keepdims=True)).exp(approximation='nonpositive-table')
            total = value.sum(0,keepdims=True,order='ordered')
            store_block(out,(0,0),value.cast('bf16').T @ right + total.T)
        schedule = Schedule(matrix_engine='sme',bf16_mode='sme-standard',tile=(16,64,32))
        types=(TensorType((32,32),'f32'),TensorType((32,64),'bf16'),TensorType((32,64),'f32'))
        with jit(mapped,schedule=schedule) as fn:
            bound,_,_ = fn._bind(types,{},type_specs=True)
            graph,_ = fn._trace_bound(bound)
        target=Target('aarch64-linux-gnu',features=('sme','sve','sve2','sme-b16f32','sme-f32f32','sme-fa64','sve-bf16'),sve_bits=512,sme_bits=512)
        selected=[]
        real=consumer_bfloat_stream.lower
        def record(*args,**kw):
            result=real(*args,**kw)
            if result is not None:selected.append(True)
            return result
        with patch.object(consumer_bfloat_stream,'lower',record):
            program=planned_arm_program(graph,'c',schedule,target)
        self.assertTrue(selected)
        ops=[i.op for i in walk(program.body)]
        self.assertIn('arm_native_bfloat_pair',ops)
        self.assertNotIn('arm_bfloat_sticky_guard',ops)
        self.assertTrue(any(i.attrs.get('bounded_exp_column') for i in walk(program.body)))

def shifted_map(x: Buffer, shift: Buffer, w: Buffer, out: Buffer, mode):
    right=load_block(w,(0,0),w.shape)
    source=load_block(x,(0,0),x.shape)
    offset=load_block(shift,(0,0),shift.shape)
    value=(source-offset).exp(approximation=mode)
    total=value.sum(0,keepdims=True,order='ordered')
    store_block(out,(0,0),value.cast('bf16').T @ right+total.T)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','allocated SVE machine required')
class ApproximateExpNativeTests(unittest.TestCase):
    def test_attention_value_width_independent_of_query(self):
        from aks import CpuTopology, bfloat16_dtype, jit
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        from examples.source_block_attention import attention

        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'unequal-attention-width'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(4831)
        def values(shape):
            return guarded_copy(rng.normal(0, .3, shape).astype(bfloat16_dtype()))
        q, k = values((2, 29, 32)), values((2, 47, 32))
        scores = q.array.astype('f8') @ k.array.astype('f8').transpose(0, 2, 1) / 32**.5
        probs = np.exp(scores - scores.max(2, keepdims=True))
        probs /= probs.sum(2, keepdims=True)
        cpus = CpuTopology.host().select(2, policy='single-numa')
        with NativePool(2, cpus=cpus, compiler=compiler) as pool:
            for width in (19, 47):
                v, out = values((2, 47, width)), guarded_empty((2, 29, width), 'f4')
                expected = probs @ v.array.astype('f8')
                for backend in ('c', 'llvm'):
                    out.array.fill(np.nan)
                    with jit(attention, compiler=compiler, pool=pool, backend=backend) as fn:
                        fn[(2, 2)](q.array, k.array, v.array, out.array,
                                   query_rows=16, key_rows=32)
                    np.testing.assert_allclose(out.array, expected, rtol=.01, atol=.001)
                    for buf in (q, k, v, out):
                        buf.check()

    def test_attention_bundle_replay(self):
        from aks import CpuTopology, FunctionBundle, jit, bfloat16_dtype
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        from examples.source_block_attention import attention
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'approx-attention-bundle'
        compiler=Compiler(cache_dir=root/'cache')
        rng=np.random.default_rng(113334)
        with NativePool(2,cpus=CpuTopology.host().select(2,policy='single-numa'),compiler=compiler) as pool:
            for backend in ('c','llvm'):
                for dtype in ('bf16','f32'):
                    storage=bfloat16_dtype() if dtype=='bf16' else 'f4'
                    inputs=[guarded_copy(rng.normal(0,.3,(8,n,64)).astype(storage)) for n in (97,129,129)]
                    out=guarded_empty((8,97,64),'f4')
                    arrays=tuple(i.array for i in inputs)+(out.array,)
                    for causal in (False,True):
                        kwargs=dict(query_rows=32,key_rows=64,probability_dtype=dtype,causal=causal,exp_approximation=MODES[0])
                        with jit(attention,compiler=compiler,pool=pool,backend=backend) as fn:
                            exe=fn[(4,8)].compile(*arrays,**kwargs)
                            with exe.prepare(*arrays,**kwargs) as call:call()
                            expected=out.array.copy()
                            path=exe.export(root/f'{backend}-{dtype}-{causal}')
                            with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('replay compiled')):
                                with FunctionBundle(path).load(pool=pool) as entry:
                                    out.array.fill(np.nan);entry(*arrays,**kwargs)
                            np.testing.assert_array_equal(out.array.view('u4'),expected.view('u4'))
                            q,k,v=(i.array[0].astype('f8') for i in inputs)
                            scores=q @ k.T/8
                            if causal:scores[np.arange(129)[None,:]>np.arange(97)[:,None]]=-1e30
                            p=np.exp(scores-scores.max(1,keepdims=True))
                            reference=p/p.sum(1,keepdims=True) @ v
                            error=np.linalg.norm(out.array[0]-reference)/np.linalg.norm(reference)
                            self.assertLess(error,.008)
                            for guard in (*inputs,out):guard.check()

    def test_shift_fallback_and_closed_consumers(self):
        from aks import jit, bfloat16_dtype
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'approx-shift-cache')
        rng=np.random.default_rng(113331)
        schedule=Schedule(matrix_engine='sme',bf16_mode='sme-standard',tile=(16,64,32))
        for backend in ('c','llvm'):
            x=guarded_empty((40,32),'f4')
            shift=guarded_empty((1,32),'f4')
            w=guarded_copy(rng.uniform(0,.2,(40,64)).astype(bfloat16_dtype()))
            out=guarded_empty((32,64),'f4')
            args=x.array,shift.array,w.array,out.array,MODES[0]
            with jit(shifted_map,compiler=compiler,backend=backend,schedule=schedule) as fn:
                exe=fn.compile(*args)
                with exe.prepare(*args) as call:
                    for bound in (0.,128.,129.,1e8):
                        shift.array[...]=np.linspace(-bound,bound,32,dtype='f4')
                        x.array[...]=shift.array-rng.uniform(0,110,x.array.shape).astype('f4')
                        call()
                        probability=np.exp((x.array-shift.array).astype('f8'))
                        expected=probability.T @ w.array.astype('f8')+probability.sum(0)[:,None]
                        np.testing.assert_allclose(out.array,expected,rtol=.017,atol=1e-35)
                        for guard in (x,shift,w,out):guard.check()

    def test_accuracy_tails_and_bundle(self):
        from aks import export_bundle, OperatorBundle
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'approx-exp'
        compiler=Compiler(cache_dir=root/'cache')
        for backend in ('c','llvm'):
            for mode in MODES:
                x=guarded_copy(inputs()[::2])
                kernel=Kernel('approx_exp_native',input_tensor('x',x.array.shape).exp(approximation=mode))
                exe=compiler.build(kernel,backend=backend,target=Target.host(),schedule=Schedule(matrix_engine='sve',tile=(1,64,1)))
                out=guarded_empty(x.array.shape,'f4')
                for delta in (0.,-.1):
                    x.array[...] += delta
                    result=exe(x=x.array,outputs=(out.array,))[0]
                    print('APPROX_EXP_ERROR',backend,mode,check(result,x.array,mode),flush=True)
                    x.check();out.check()
                path=root/(backend+'-'+mode)
                export_bundle(exe,path)
                with patch('aks.runtime.Compiler.build',side_effect=AssertionError('unexpected compile')):
                    check(OperatorBundle(path).load()(x=x.array)[0],x.array,mode)
