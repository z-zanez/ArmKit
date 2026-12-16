from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, jit, load_function
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.auto_schedule import _default_schedule
from aks.jit import _plan_source
from test_auto_schedule import TARGET, offline_compiler
from test_sve_gemm_split import instructions


def product(a, x):
    return a @ x


def fused(a, x, bias):
    return (a @ x + bias).relu()


class MatvecTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_widening_at_load_and_scalar_epilogue(self):
        from aks import bfloat16_dtype
        from aks.runtime import Compiler
        from aks.sme_matvec import default_seed
        from aks.target import Target
        from test_sme_widened_operand import ordered_reference
        target, compiler = Target.host(), Compiler()
        rng = np.random.default_rng(891)
        lanes = target.sme_bits // 32
        m, k = 2 * lanes + 7, 3 * lanes + 3
        for dt, dtype in [('i8', 'i1'), ('u8', 'u1'), ('f16', 'f2'), ('bf16', bfloat16_dtype())]:
            a = input_tensor('a', (m, k, 1), dt)
            x = input_tensor('x', (1, k), dt)
            scale = input_tensor('scale', ())
            bias = input_tensor('bias', (m,))
            product = a.cast('f32').reshape(m, k) @ x.T.cast('f32')
            graph = Kernel('converted_column', product.reshape(1, m) * scale + bias)
            schedule = default_seed(graph, target)
            self.assertIsNotNone(schedule)
            def data(shape):
                if dt in ('i8', 'u8'):
                    return rng.integers(-128, 128, shape).astype(dtype)
                return rng.normal(size=shape).astype(dtype)
            w, v = data(a.shape), data(x.shape)[:, ::-1]
            b = rng.normal(size=m).astype('f4')
            s = np.array(-0.375, dtype='f4')
            for backend in ('c','llvm'):
                exe = compiler.build(graph, backend=backend, schedule=schedule)
                for matrix, offset in ((w, b), (w[:, ::-1], b), (w, b[::-1])):
                    out = np.empty((1, m), dtype='f4')
                    exe(a=matrix, x=v, scale=s, bias=offset, outputs=(out,))
                    expected = ordered_reference(matrix[..., 0], v.T).T * s + offset
                    np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))

    def test_column_epilogue_rejects_reordered_results(self):
        from aks.sme_matvec import default_seed
        w = input_tensor('w', (35, 25, 1))
        x = input_tensor('x', (25, 1))
        p = w.reshape(35, 25) @ x
        # Changing the order of non-unit axes or slicing the result cannot
        # be erased even when the final element count matches the product.
        for bad in (p.reshape(5, 7).T.reshape(35), p[::-1], p + x[0, 0]):
            self.assertIsNone(default_seed(Kernel('reject', bad), TARGET))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_unit_axis_epilogue_is_one_kernel(self):
        from aks.runtime import Compiler
        from aks.sme_matvec import matches
        from aks.target import Target
        from test_sme_widened_operand import ordered_reference
        target, compiler = Target.host(), Compiler()
        lanes = target.sme_bits // 32
        m, k = 3 * lanes + 1, lanes + 1
        w = input_tensor('w', (m, 1, k, 1))
        x = input_tensor('x', (1, k))
        b = input_tensor('b', (m,))
        p = w.reshape(m, k) @ x.T
        graph = Kernel('column_update', (b.reshape(m, 1) - p).reshape(m, 1, 1).transpose(1, 0, 2))
        rng = np.random.default_rng(719)
        w0, x0, b0 = [rng.normal(size=n.shape).astype('f4') for n in (w, x, b)]
        for backend in ('c', 'llvm'):
            schedule, plan = _plan_source(graph, compiler, target, backend, None)
            self.assertIsNone(plan)
            from aks.arm_pipeline import plan_arm_request
            lowering, blocks, _ = plan_arm_request(graph, schedule, target)
            self.assertTrue(matches(blocks.kernel, lowering, target))
            exe = compiler.build(graph, backend=backend, schedule=schedule)
            for a, bias in ((w0, b0), (w0, b0[::-1]), (w0[:, :, ::-1], b0)):
                out = np.full((m+2,), -99, dtype='f4')
                exe(w=a, x=x0, b=bias, outputs=(out[None, 1:-1, None],))
                ref = bias - ordered_reference(a.reshape(m, k), x0.T)[:, 0]
                np.testing.assert_array_equal(out[1:-1].view('u4'), ref.view('u4'))
                np.testing.assert_array_equal(out[[0, -1]], [-99, -99])

    def test_innermost_k_survives_unit_axis_views(self):
        from aks import plan_composition
        from aks.sme_matvec import default_seed, matches
        lanes = TARGET.sme_bits // 32
        m, k = 3 * lanes + 1, lanes + 5
        a = input_tensor('a', (m, k, 1))
        x = input_tensor('x', (k, 1))
        graph = Kernel('view_product', a.reshape(m, k) @ x)
        for backend in ('c', 'llvm'):
            plan = plan_composition(graph, compiler=offline_compiler(), target=TARGET, backend=backend)
            first = plan.stages[0]
            self.assertTrue(matches(first.kernel, first.schedule, TARGET))
            explicit = Schedule(matrix_engine='sme', tile=(lanes, 2*lanes, 32))
            plan = plan_composition(graph, compiler=offline_compiler(), target=TARGET,
                                    backend=backend, matrix_schedule=explicit)
            self.assertEqual(plan.stages[0].schedule, explicit)
        for view in (a[:, ::-1, 0], input_tensor('b', (k, m)).T,
                     input_tensor('c', (m, k, 2))[:, :, 0]):
            self.assertIsNone(default_seed(Kernel('other_stride', view @ x), TARGET))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_view_product_order_and_layout_guard(self):
        from aks.runtime import Compiler
        from aks.sme_matvec import default_seed
        from aks.target import Target
        from test_sme_widened_operand import ordered_reference
        compiler, target = Compiler(), Target.host()
        lanes = target.sme_bits // 32
        m, k = 2 * lanes + 3, lanes + 7
        graph = Kernel('view_product', input_tensor('a', (m, k, 1))[:, :, 0] @
                       input_tensor('x', (k, 1)))
        rng = np.random.default_rng(713)
        data = rng.normal(size=(m, k, 1)).astype('f4')
        x = rng.normal(size=(k, 1)).astype('f4')[::-1]
        schedule = replace(default_seed(graph, target), output_layout='strided')
        for backend in ('c', 'llvm'):
            exe = compiler.build(graph, backend=backend, schedule=schedule)
            for a in (data, data[::-1], data[:, ::-1], np.asfortranarray(data)):
                out = np.full((m+2, 1), -99, dtype='f4')
                exe(a=a, x=x, outputs=(out[-2:0:-1],))
                ref = ordered_reference(a[:, :, 0], x)
                np.testing.assert_array_equal(out[-2:0:-1].view('u4'), ref.view('u4'))
                np.testing.assert_array_equal(out[[0,-1], 0], [-99, -99])

    def test_vector_rows_keep_ordered_fma_and_all_widths(self):
        for bits in (128, 256, 512, 1024, 2048):
            target = replace(TARGET, sve_bits=bits)
            lanes = bits // 32
            for m, k in ((1, 1), (lanes+1, 7), (4*lanes+1, 13), (7, 0), (0, 7)):
                kernel = Kernel('matvec', product(input_tensor('a', (m,k)), input_tensor('x', (k,1))))
                program = lower_sve(kernel, Schedule(matrix_engine='sve', tile=(1,4*lanes,1)), target)
                ops = list(instructions(program.body))
                groups = [op for op in ops if op.op == 'reduce_group']
                self.assertEqual(bool(groups), bool(m))
                if m:
                    for group in groups:
                        self.assertEqual(group.attrs['extent'], k)
                        self.assertEqual(len(group.attrs['accs']), min(4,(m+lanes-1)//lanes))
                    self.assertTrue(all(op.attrs.get('vector_axis') == 0 for op in ops if op.op == 'arm_store'))
                for emitter in (VectorCEmitter(), VectorLLVMEmitter()):
                    self.assertTrue(emitter.emit(program))

    def test_default_selection_and_explicit_boundary(self):
        compiler = offline_compiler()
        for backend in ('llvm', 'c'):
            kernel = Kernel('select_matvec', product(input_tensor('a',(65,31)),input_tensor('x',(31,1))))
            selected = _default_schedule(kernel, compiler=compiler, target=TARGET, backend=backend)
            self.assertEqual(selected.matrix_engine, 'sve')
            self.assertEqual(selected.tile, (4,64,1))
            self.assertEqual(selected.math_mode, 'fast')
            explicit = Schedule(matrix_engine='sme',tile=(16,16,32))
            self.assertEqual(_plan_source(kernel,compiler,TARGET,backend,explicit),(explicit,None))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires allocated LX2')
class NativeMatvecTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('AKS_MATVEC_PARALLEL_TESTS') == '1', 'requires four allocated CPUs')
    def test_default_parallel_task_slices(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'matvec-parallel')
        cpus = CpuTopology.host().select(4,policy='single-numa')
        with NativePool(4,cpus=cpus,compiler=compiler) as pool:
            for backend in ('llvm','c'):
                for layout in ('C','F','negative'):
                    a = np.array(np.arange(513*129,dtype='f4').reshape(513,129)%9-4,
                                 order='F' if layout == 'F' else 'C')
                    x = (np.arange(129,dtype='f4').reshape(129,1)%5-2)/8
                    if layout == 'negative': a,x = a[::-1,::-1],x[::-1]
                    with jit(product,compiler=compiler,pool=pool,backend=backend) as function:
                        compiled = function.compile(a,x)
                        self.assertEqual(compiled.schedule.threads,4)
                        output = guarded_empty((513,1),'f4')
                        workspace = guarded_empty((compiled.workspace_bytes,),'u1')
                        with compiled.prepare(a,x,outputs=output.array,workspace=workspace.array) as prepared:
                            for replay in range(2):
                                a[...] *= -1
                                prepared()
                                np.testing.assert_array_equal(output.array,a.astype('f8')@x.astype('f8'))
                                output.check();workspace.check()

    def test_empty_reduction_tails_and_strided_outputs(self):
        from aks.runtime import Compiler
        from test_output_layout import destination
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'matvec-edges')
        for backend in ('llvm','c'):
            for m,k in ((0,7),(1,0),(65,0),(1,3),(17,7),(65,9)):
                a = (np.arange(m*k,dtype='f4').reshape(m,k)%9-4)/8
                x = (np.arange(k,dtype='f4').reshape(k,1)%5-2)/8
                expected = a.astype('f8')@x.astype('f8')
                kernel = Kernel('matvec_edges',product(input_tensor('a',a.shape),input_tensor('x',x.shape)))
                schedule = Schedule(matrix_engine='sve',tile=(1,64,1),output_layout='strided')
                executable = compiler.build(kernel,backend=backend,schedule=schedule)
                for mode in ('plain','padded','reverse'):
                    storage,output,touched = destination((m,1),'f4',mode)
                    executable(a=a,x=x,outputs=(output,))
                    np.testing.assert_array_equal(output,expected)
                    np.testing.assert_array_equal(storage[~touched],93)

    def test_ordered_reference_layouts_epilogues_and_export(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'sve-matvec'
        root.mkdir(parents=True,exist_ok=False)
        compiler = Compiler(cache_dir=root/'cache')
        rng = np.random.default_rng(1953)
        for backend in ('llvm','c'):
            for layout in ('C','F','negative'):
                for operation in (product,fused):
                    a = np.array(rng.normal(size=(69,37)),dtype='f4',order='F' if layout == 'F' else 'C')
                    x = rng.normal(size=(37,1)).astype('f4')
                    bias = rng.normal(size=(138,1)).astype('f4')[::2]
                    if layout == 'negative': a, x, bias = a[::-1,::-1], x[::-1], bias[::-1]
                    arrays = (a,x) if operation is product else (a,x,bias)
                    # The old column-vector loop is an ordered FMA reference.
                    old = Schedule(matrix_engine='sve',tile=(4,64,1),vector_loop='split')
                    with jit(operation,compiler=compiler,backend=backend,schedule=old) as reference:
                        strict = Schedule(matrix_engine='sve',tile=(1,64,1))
                        with jit(operation,compiler=compiler,backend=backend,schedule=strict) as function:
                            compiled = function.compile(*arrays)
                            output = guarded_empty((69,1),'f4')
                            workspace = guarded_empty((compiled.workspace_bytes,),'u1')
                            with compiled.prepare(*arrays,outputs=output.array,workspace=workspace.array) as prepared:
                                for replay in range(2):
                                    a[...] *= np.float32(-0.75)
                                    expected = reference(*arrays).copy()
                                    prepared()
                                    np.testing.assert_array_equal(output.array,expected)
                                    output.check(); workspace.check()
                            bundle = compiled.export(root/f'{backend}-{layout}-{operation.__name__}')
                            with patch.object(Compiler,'build',side_effect=AssertionError('recompiled')):
                                with load_function(bundle) as loaded:
                                    np.testing.assert_array_equal(loaded(*arrays),expected)


if __name__ == '__main__': unittest.main()
