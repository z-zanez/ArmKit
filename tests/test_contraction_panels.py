import os
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from aks import Kernel, Target, input_tensor, jit
from aks.contraction_panels import panel_schedule, row_product_chain
from aks.partition import partition


class ContractionPanelTests(unittest.TestCase):
    def test_packed_panels_require_the_dtype_feature_and_preserve_k_groups(self):
        from aks.contraction_panels import packed_panel_schedule
        from aks.performance_profile import bundled_profile
        profile = bundled_profile('480fd220-llvm')
        for dtype, feature, group in [('i8', 'sme-i8i32', 4), ('f16', 'sme-f16f32', 2)]:
            x, w, v = (input_tensor(name, shape, dtype) for name, shape in
                       zip(('x', 'w', 'v'), ((231, 37), (37, 91), (91, 29))))
            graph = Kernel('chain', (x @ w).cast(dtype) @ v)
            target = replace(self.target, features=('sve', 'sve2', 'sme', feature))
            selected = packed_panel_schedule(graph, target, 32, profile)
            self.assertEqual(selected.tile[-1], group)
            self.assertEqual(selected.threads, len(partition(graph, selected).tasks))
            self.assertIsNone(packed_panel_schedule(graph, self.target, 32, profile))
            self.assertIsNone(packed_panel_schedule(graph, target, 32, None))
            x, w, v = (input_tensor(name, shape, dtype) for name, shape in
                       zip(('x', 'w', 'v'), ((192, 32), (32, 64), (64, 48))))
            aligned = Kernel('chain', (x @ w).cast(dtype) @ v)
            from aks.contraction_panels import check_serial_alternative
            self.assertTrue(check_serial_alternative(aligned, selected, 32))
            self.assertFalse(check_serial_alternative(graph, selected, 32))

    def setUp(self):
        self.a = input_tensor('a', (37, 5))
        self.b = input_tensor('b', (5, 7))
        self.c = input_tensor('c', (7, 3))
        self.bias = input_tensor('bias', (7,))
        self.target = Target('aarch64-linux-gnu', features=('sve', 'sme', 'sme-f32f32'),
                             sve_bits=512, sme_bits=512)

    def test_row_centering_and_affine_projection(self):
        raw = self.a @ self.b
        for field in (raw + self.bias, raw - raw.sum(1, keepdims=True)):
            kernel = Kernel('projection', field @ self.c)
            schedule = panel_schedule(kernel, self.target, 4)
            self.assertIsNotNone(schedule)
            plan = partition(kernel, schedule)
            rng = np.random.default_rng(146)
            arrays = {n.attr('name'): rng.integers(-2, 3, n.shape).astype('f4')
                      for n in kernel.inputs}
            expected, = kernel.interpret(**arrays)
            actual = np.empty_like(expected)
            for task in plan.tasks:
                result, = task.kernel.interpret(**task.bind(arrays))
                plan.output_view(actual, task)[...] = result
            np.testing.assert_array_equal(actual, expected)

    def test_shared_reduction_and_unrelated_products(self):
        x = self.a @ self.b
        self.assertFalse(row_product_chain(Kernel('cross_row', (x - x.sum(0)) @ self.c)))
        other = input_tensor('right', (5, 7))
        self.assertFalse(row_product_chain(Kernel('independent', x + self.a @ other)))

    def test_single_row_tail_preserves_free_axis(self):
        a = input_tensor('a', (33, 5))
        x = a @ self.b
        graph = Kernel('projection', (x - x.sum(1, keepdims=True)) @ self.c)
        tasks = partition(graph, panel_schedule(graph, self.target, 4)).tasks
        self.assertEqual(tasks[-1].kernel.outputs[0].shape[0], 1)
        self.assertTrue(all(row_product_chain(task.kernel) for task in tasks))

    def test_rhs_preparation_cost_depends_on_storage_precision(self):
        def rows(dtype):
            x,w,v=(input_tensor(name,shape,dtype) for name,shape in
                   zip(('x','w','v'),((193,47),(47,80),(80,33))))
            graph=Kernel('chain',(x@w).cast(dtype)@v)
            return panel_schedule(graph,self.target,32).task_shape[0]
        self.assertGreater(rows('bf16'),rows('f32'))

    def test_alternative_is_admitted_independently(self):
        from aks.compiler_pipeline import plan_source
        x,w,v=(input_tensor(name,shape,'bf16') for name,shape in
               zip(('x','w','v'),((256,64),(64,96),(96,64))))
        kernel=Kernel('chain',(x@w).cast('bf16')@v)
        for original in (SimpleNamespace(workspace_bytes=10**10), NotImplementedError()):
            compiler=Mock()
            compiler.inspect.side_effect=[original,SimpleNamespace(workspace_bytes=512)]
            chosen, composition=plan_source(kernel,compiler,self.target,'llvm',None,workers=32)
            self.assertEqual(chosen.task_shape,(64,0))
            self.assertIsNone(composition)

    def test_wider_panel_exact_cover_and_retained_subtile_tail(self):
        from aks.contraction_panels import whole_panel_alternative
        for extent, dtype, expected in ((256,'bf16',64),(257,'bf16',None),(256,'f32',None)):
            x,w,v=(input_tensor(name,shape,dtype) for name,shape in
                   zip(('x','w','v'),((extent,64),(64,96),(96,64))))
            graph=Kernel('chain',(x@w).cast(dtype)@v)
            plan=panel_schedule(graph,self.target,32)
            alternative=whole_panel_alternative(graph,plan)
            self.assertEqual(alternative.task_shape[0] if alternative else None,expected)

        x, w, v = (input_tensor(name, shape, 'bf16') for name, shape in
                   zip(('x', 'w', 'v'), ((161, 16), (16, 32), (32, 16))))
        graph = Kernel('chain', (x @ w).cast('bf16') @ v)
        plan = replace(panel_schedule(graph, self.target, 32), task_shape=(16, 0), threads=11)
        wider = whole_panel_alternative(graph, plan)
        self.assertEqual((wider.task_shape, wider.threads), ((32, 0), 6))

    def test_typed_row_panels_preserve_the_rounding_boundary(self):
        from aks.sme_operand_fusion import widen_bfloat_product
        for dtype in ('bf16','f32','f16','i8','f64'):
            x,w,v = (input_tensor(name,shape,dtype) for name,shape in
                     zip(('x','w','v'),((65,7),(7,17),(17,9))))
            mid=x@w
            graph=Kernel('basis',(mid.cast(dtype))@v)
            self.assertTrue(row_product_chain(graph))
            schedule=panel_schedule(graph,self.target,4)
            self.assertEqual(schedule is not None,dtype in ('bf16','f32'))
            if dtype != 'bf16':
                continue
            self.assertEqual(schedule.bf16_mode,'strict')
            widened=widen_bfloat_product(graph,row_chain=True)
            self.assertTrue(all(node.args[0].dtype.value=='f32' for node in widened.nodes
                                if node.op=='matmul'))
            self.assertTrue(any(node.op=='cast' and node.dtype.value=='bf16'
                                and node.args[0].op=='matmul' for node in widened.nodes))
            unsupported=replace(self.target,features=('sve','sme'))
            self.assertIsNone(panel_schedule(graph,unsupported,4))
            across=(mid-mid.sum(0)).cast(dtype)@v
            self.assertIsNone(panel_schedule(Kernel('across',across),self.target,4))


def centered_projection(x, basis, weights, bias):
    z = x @ basis + bias
    return (z - z.sum(1, keepdims=True) / z.shape[1]) @ weights


def rounded_projection(x, basis, weights, bias):
    return (x @ basis + bias).cast('bf16') @ weights


def two_products(x, left, right):
    return (x @ left) @ right


@unittest.skipUnless(os.getenv('AKS_NATIVE_TESTS') == '1', 'requires scheduled LX2')
class BoundPanelTests(unittest.TestCase):
    def test_private_scratch_with_ragged_and_concurrent_branches(self):
        from aks import Schedule
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        rng = np.random.default_rng(42)
        x, w, v = (rng.integers(-2, 3, shape).astype('f4') for shape in
                   ((65, 47), (47, 80), (80, 41)))
        target = (x @ w) @ v
        with NativePool(2, compiler=compiler) as pool:
            lanes = pool.target.sme_bits // 32
            sched = Schedule(matrix_engine='sme', tile=(lanes, 2 * lanes, 1), threads=2,
                             task_shape=(lanes, 0), workspace_reuse=True, task_policy='static')
            with jit(two_products, compiler=compiler, pool=pool, schedule=sched) as fn:
                core = fn.compile(x, w, v)
                with core.prepare(x, w, v) as left, core.prepare(-x, w, v) as right:
                    a, b = left.native_call, right.native_call
                    self.assertLess(a.workspace.nbytes, core.workspace_bytes)
                    self.assertFalse(np.shares_memory(a.workspace, b.workspace))
                    for policy in ('dynamic', 'ready'):
                        pool.prepare_graph((a, b), policy=policy)()
                        np.testing.assert_array_equal(a.outputs[0], target)
                        np.testing.assert_array_equal(b.outputs[0], -target)

    def test_rounded_chain_on_tail_rows_and_changed_inputs(self):
        from aks import bfloat16_dtype
        dtype=bfloat16_dtype()
        rng=np.random.default_rng(843)
        x,w,v=(rng.integers(-8,9,size).astype(dtype) for size in ((65,7),(7,17),(17,9)))
        bias=np.linspace(.49,.51,17,dtype='f4')
        with jit(rounded_projection,backend=os.environ.get('AKS_TEST_BACKEND','llvm')) as fn:
            args=(x,w,v,bias)
            handle=fn.compile(*args)
            self.assertIsNotNone(handle.schedule)
            self.assertEqual(handle.schedule.bf16_mode,'strict')
            first=None
            for altered in (False,True):
                if altered:
                    x[-1]=np.inf
                    x[0]=np.nan
                with np.errstate(invalid='ignore'):
                    mid=x.astype('f4')@w.astype('f4')+bias
                    expected=mid.astype(dtype).astype('f4')@v.astype('f4')
                actual=fn(*args)
                np.testing.assert_array_equal(actual,expected)
                if not altered:
                    self.assertFalse(np.array_equal(expected,mid@v.astype('f4')))
                    first=actual
            self.assertTrue(np.isfinite(first).all())

    def test_external_epilogue_operand_survives_partition_and_rebinding(self):
        rng = np.random.default_rng(317)
        values = [rng.normal(0, .15, size).astype('f4')
                  for size in ((65, 7), (7, 33), (33, 17), (33,))]
        with jit(centered_projection, backend=os.environ.get('AKS_TEST_BACKEND', 'llvm')) as fn:
            result = fn(*values)
            expected = centered_projection(*values)
            np.testing.assert_allclose(result, expected, atol=2e-6, rtol=2e-5)
            values[-1] = rng.normal(0, .15, 66).astype('f4')[::-2]
            np.testing.assert_allclose(fn(*values), centered_projection(*values), atol=2e-6, rtol=2e-5)
            np.testing.assert_allclose(result, expected, atol=2e-6, rtol=2e-5)
