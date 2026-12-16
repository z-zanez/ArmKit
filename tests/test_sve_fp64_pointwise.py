"""Scheduled native validation of general FP64 expression vectorization."""
import json
import os
from pathlib import Path
import platform
import unittest
import numpy as np
from aks import CpuTopology, Kernel, Schedule, input_tensor
from aks.runtime import Compiler
from aks.auto_schedule import _default_schedule


class SourceFP64Tests(unittest.TestCase):
    def test_shared_scalar_sums_preserve_each_order_and_use_no_workspace(self):
        from test_auto_schedule import TARGET, offline_compiler
        from aks.compiler_pipeline import plan_source
        x = input_tensor('x', (41,), 'f64')
        kernel = Kernel('statistics', (x * x).sum(0, order='reassociated') + x.sum(0, order='ordered'))
        for backend, ordered, unordered in [('c', 'svadda_f64', 'svaddv_f64'),
                                            ('llvm', 'sve.fadda.', 'sve.faddv.')]:
            cc = offline_compiler()
            schedule, stages = plan_source(kernel, cc, TARGET, backend, None, allow_host_queries=False)
            self.assertIsNone(stages)
            source, _, metadata = cc._source(kernel, backend, schedule, TARGET)
            self.assertIn(ordered, source)
            self.assertIn(unordered, source)
            self.assertEqual(metadata['workspace_bytes'], 0)

    def test_reductions_must_be_independent_and_share_an_input(self):
        from aks.sve_fp64_pointwise import _supported, shared_sums
        x = input_tensor('x', (21,), 'f64')
        y = input_tensor('y', (21,), 'f64')
        for value in (x.sum(0) + y.sum(0), (x + x.sum(0)).sum(0)):
            self.assertFalse(shared_sums(Kernel('reduce', value), _supported))

    def test_complete_byte_fields_share_one_load_but_missing_fields_do_not(self):
        from test_auto_schedule import TARGET, offline_compiler
        from aks.compiler_pipeline import plan_source
        for dtype in ('u8', 'i8'):
            x = input_tensor('x', (152,), dtype)
            fields = [x[i::8].cast('f64') for i in range(8)]
            for count in (7, 8):
                a, b = fields[0], fields[1]
                for field in fields[2:count]:
                    b = b + field
                g = Kernel('fields', a.sum(0) + b.sum(0))
                for backend, packed in [('c', 'svreinterpret_s64_u8(svld1_u8'),
                                        ('llvm', 'llvm.masked.load.nxv2i64.p0')]:
                    cc = offline_compiler()
                    schedule, _ = plan_source(g, cc, TARGET, backend, None, allow_host_queries=False)
                    source = cc._source(g, backend, schedule, TARGET)[0]
                    self.assertEqual(packed in source, count == 8)

    def test_binary_powers_keep_the_multiply_and_floating_exponents_keep_pow(self):
        from test_auto_schedule import TARGET, offline_compiler
        from aks.compiler_pipeline import plan_source
        from aks.sve_pow import binary_exponent
        for dtype in ('f32', 'f64'):
            x = input_tensor('x', (3, 19), dtype)
            exponent = input_tensor('e', (3, 38), 'i32')[:, ::2].cast(dtype)
            kernel = Kernel('scaled', x * (2.0 ** exponent))
            self.assertIsNone(binary_exponent(2.0 ** x))
            self.assertIsNone(binary_exponent(3.0 ** exponent))
            for backend in ('c', 'llvm'):
                compiler = offline_compiler()
                schedule, stages = plan_source(kernel, compiler, TARGET, backend, None, allow_host_queries=False)
                self.assertIsNone(stages)
                source = compiler._source(kernel, backend, schedule, TARGET)[0]
                self.assertIn('svscale_' if backend == 'c' else 'llvm.aarch64.sve.fscale', source)
                self.assertIn('svmul_' if backend == 'c' else 'fmul', source)

    def test_terminal_sum_respects_order(self):
        from test_auto_schedule import TARGET, offline_compiler
        from aks.compiler_pipeline import plan_source
        x = input_tensor('x', (3, 67), 'f64')
        for order, op in [('ordered', 'fadda'), ('reassociated', 'faddv')]:
            compiler = offline_compiler()
            kernel = Kernel('reduce', (x * x).sum(-1, order=order))
            schedule, stages = plan_source(kernel, compiler, TARGET, 'llvm', None, allow_host_queries=False)
            self.assertIsNone(stages)
            ir = compiler._source(kernel, 'llvm', schedule, TARGET)[0]
            self.assertIn('llvm.aarch64.sve.' + op + '.nxv2f64', ir)


def verify(output):
    assert platform.machine() == 'aarch64' and os.environ.get('BATCH_JOB_ID')
    out=Path(output); out.mkdir(parents=True, exist_ok=True)
    os.sched_setaffinity(0,CpuTopology.host().select(1,policy='single-numa'))
    compiler=Compiler(cache_dir=out/'cache')
    from aks.target import Target
    target=Target.host()
    rng=np.random.default_rng(735)
    rows=[]
    shapes=[(1,), (7,), (9,), (33,), (3,17), (2,3,65), (0,9), (4,0)]
    for shape in shapes:
        a=input_tensor('a',shape,'f64')
        b=input_tensor('b',(1,)*len(shape),'f64')
        c=input_tensor('c',(),'f64')
        kernel=Kernel('pointwise',(a*b+c)*(a+0.125)-b)
        for backend in ('llvm','c'):
            strict=compiler.build(kernel,backend=backend,schedule=Schedule(output_layout='strided'))
            chosen=_default_schedule(kernel,compiler=compiler,target=target,backend=backend)
            assert chosen.matrix_engine=='sve', chosen
            candidate=compiler.build(kernel,backend=backend,target=target,
                schedule=Schedule(matrix_engine='sve',tile=(1,32,1),output_layout='strided'))
            for layout in ('plain','step','reverse','transpose'):
                for special in (False,True):
                    base=rng.standard_normal((*shape[:-1],shape[-1]*2))
                    data=base[...,::2]
                    if layout=='plain': data=np.ascontiguousarray(data)
                    if layout=='reverse': data=data[...,::-1]
                    if layout=='transpose' and len(shape)>1:
                        data=np.ascontiguousarray(data.swapaxes(0,-1)).swapaxes(0,-1)
                    if special and data.size:
                        values=np.array([0.,-0.,np.inf,-np.inf,np.nan,1e-310,-1e-310,1e150])
                        data.flat[:min(data.size,len(values))]=values[:min(data.size,len(values))]
                    arrays=[]
                    storage=[]
                    for _ in range(2):
                        buf=np.full((*shape[:-1],shape[-1]*2+3),12345.,dtype='f8')
                        view=buf[...,1:1+2*shape[-1]:2]
                        if layout=='reverse': view=view[...,::-1]
                        arrays.append(view); storage.append(buf)
                    inputs=dict(a=data,b=np.full((1,)*len(shape),1.75),c=np.array(-0.375))
                    before=data.copy()
                    strict.prepare(**inputs,outputs=(arrays[0],))()
                    candidate.prepare(**inputs,outputs=(arrays[1],))()
                    np.testing.assert_array_equal(arrays[0],arrays[1])
                    finite=~np.isnan(arrays[0])
                    np.testing.assert_array_equal(arrays[0][finite].view('u8'),arrays[1][finite].view('u8'))
                    np.testing.assert_array_equal(storage[0],storage[1])
                    for buf in storage:
                        np.testing.assert_array_equal(buf[...,::2],12345.)
                        np.testing.assert_array_equal(buf[...,-2:],12345.)
                    np.testing.assert_array_equal(data,before)
                    rows.append(dict(shape=shape,backend=backend,layout=layout,special=special,status='passed'))
            print(shape,backend,'passed',flush=True)
    (out/'report.json').write_text(json.dumps(dict(status='passed',checks=len(rows),rows=rows),indent=2))
    print('POINTWISE_VALIDATION_PASSED',len(rows),flush=True)


@unittest.skipUnless(platform.machine()=='aarch64' and os.environ.get('AKS_TEST_ARTIFACTS'),
                     'requires native Arm test artifacts')
class NativeFP64PointwiseTests(unittest.TestCase):
    def test_pair_load_needs_high_word_and_unit_source_stride(self):
        from aks.target import Target
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'paired')
        for start, length in ((0, 70), (1, 71), (0, 69)):
            data = input_tensor('data', (3, length), 'i32')
            graph = Kernel('periodic_cast', data[:, start::2].cast('f64'))
            raw = np.resize(np.array([-(2**31), -2, 13, 2**31-1, 0], 'i4'), data.shape)
            for backend in ('llvm', 'c'):
                host = Target.host()
                sched = Schedule(matrix_engine='sve', tile=(1, host.sve_bits//32, 1))
                src = compiler._source(graph, backend, sched, host)[0]
                marker = 'svtrn1_b32' if backend == 'c' else 'llvm.masked.load.nxv2i64.p0'
                self.assertEqual(marker in src, length - start == 70)
                exe = compiler.build(graph, schedule=sched, backend=backend)
                for view in (raw, raw[::-1], raw[:, ::-1], np.broadcast_to(raw[:, :1], raw.shape)):
                    actual, = exe(data=view)
                    np.testing.assert_array_equal(actual, view[:, start::2].astype('f8'))

    def test_binary_scale_extremes_and_strided_ordered_sum(self):
        from aks.target import Target

        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'binary-scale')
        powers = np.array([-2147483648, -1075, -1074, -1022, -150, -149, 0, 1,
                           127, 128, 1023, 1024, 2147483647], dtype='i4')
        for dtype, storage in [('f64', 'f8'), ('f32', 'f4')]:
            x = input_tensor('x', (3, 35), dtype)
            e = input_tensor('e', (35,), 'i32')
            raw = np.resize(np.array([-0., 0., 1., -1., .5, np.inf, np.nan], dtype=storage), x.shape)
            inputs = dict(x=raw[:, ::-1], e=np.resize(powers, 35)[::-1])
            graph = Kernel('scale', x * (2.0 ** e.cast(dtype)))
            with np.errstate(all='ignore'):
                expected = inputs['x'] * np.exp2(inputs['e'].astype(storage))
            for backend in ('llvm', 'c'):
                schedule = _default_schedule(graph, compiler=compiler, target=Target.host(), backend=backend)
                actual, = compiler.build(graph, schedule=schedule, backend=backend)(**inputs)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(np.signbit(actual[expected == 0]), np.signbit(expected[expected == 0]))
        x = input_tensor('x', (3, 67), 'f64')
        graph = Kernel('order', x.sum(1, order='ordered'))
        rows = np.resize(np.array([1.e20, 1., -1.e20, -3., 1., 2.]), x.shape)[:, ::-1]
        for backend in ('llvm', 'c'):
            schedule = _default_schedule(graph, compiler=compiler, target=Target.host(), backend=backend)
            actual, = compiler.build(graph, schedule=schedule, backend=backend)(x=rows)
            expected = np.zeros(3, dtype='f8')
            for column in rows.T:
                expected += column
            np.testing.assert_array_equal(actual.view('u8'), expected.view('u8'))

    def test_three_dimensional_neighborhood_and_tails(self):
        shape=(9,13,17)
        a=input_tensor('a',shape,'f64')
        def expr(v):
            return (v[1:-1,1:-1,1:-1]*-6.0+v[:-2,1:-1,1:-1]
                +v[2:,1:-1,1:-1]+v[1:-1,:-2,1:-1]+v[1:-1,2:,1:-1]
                +v[1:-1,1:-1,:-2]+v[1:-1,1:-1,2:])
        kernel=Kernel('three_dimensional',expr(a))
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'fp64-three-dimensional')
        from aks.target import Target
        target=Target.host()
        data=np.random.default_rng(29).normal(size=shape)
        for backend in ('llvm','c'):
            schedule=_default_schedule(kernel,compiler=compiler,target=target,backend=backend)
            self.assertEqual(schedule.matrix_engine,'sve')
            binary=compiler.build(kernel,backend=backend,target=target,schedule=schedule)
            actual=binary(a=data)[0]
            np.testing.assert_array_equal(actual,expr(data))

    def test_shapes_strides_broadcasts_special_values_and_guards(self):
        affinity=os.sched_getaffinity(0)
        try:
            verify(Path(os.environ['AKS_TEST_ARTIFACTS'])/'fp64-pointwise')
        finally:
            os.sched_setaffinity(0,affinity)


if __name__=='__main__': unittest.main()
