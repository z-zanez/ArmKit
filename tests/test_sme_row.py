from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, select
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.lowering import Instruction, Value
from aks.sme_outline import tile_regions


TARGET = Target('aarch64-linux-gnu', features=('sve', 'sve2', 'sme', 'sme-f32f32'),
                sve_bits=512, sme_bits=512)


def kernel(m, n, k, *, masked=False, dtype='f32'):
    a, b = input_tensor('a', (m, k), dtype), input_tensor('b', (k, n), dtype)
    bias, previous = input_tensor('bias', (n,)), input_tensor('previous', (m, 1))
    neg_inf = input_tensor('neg_inf', ())
    scores = a @ b * .125 + bias
    if masked:
        scores = select(input_tensor('mask', (m, n), 'bool'), scores, neg_inf)
    maximum = scores.max(1, keepdims=True)
    maximum = select(previous > maximum, previous, maximum)
    shift = select(maximum > neg_inf, maximum, 0)
    probabilities = (scores - shift).exp()
    total = probabilities.sum(1, keepdims=True)
    normalized = probabilities / select(total > 0, total, 1)
    return Kernel('row_epilogue', (normalized, maximum, total, maximum + total.log(),
                                   scores.sum(1), scores.min(1)))


def operations(block):
    for instruction in block:
        yield instruction
        yield from operations(instruction.body)


class RowLoweringTests(unittest.TestCase):
    def test_complete_row_export_and_no_intermediate_workspace(self):
        graph = kernel(17, 19, 13, masked=True)
        p = lower_sme(graph, Schedule(matrix_engine='sme'), TARGET)
        body = list(operations(p.body))
        self.assertEqual(sum(i.op == 'arm_za_read' for i in body), 2)
        self.assertFalse(any(i.op.startswith('arm_workspace_') or i.op == 'pack_store' for i in body))
        self.assertEqual({n.attr('name') for n in p.kernel.inputs}, {'a', 'b', 'bias', 'previous', 'mask', 'neg_inf'})
        self.assertTrue(any(i.op == 'arm_horizontal_sum' for i in body))
        for emitter in (ArmCEmitter, ArmLLVMEmitter):
            code = emitter().emit(p)
            self.assertNotIn('cblas', code)
        c = ArmCEmitter().emit(p)
        self.assertIn('"fmla %0.s, %1/m, %2.s, %3.s"', c)
        self.assertIn('"fexpa %0.s, %1.s"', c)
        self.assertNotIn('svmla_f32_m', c)
        self.assertNotIn('svexpa_f32', c)

    def test_grids_unrolling_outlining_and_empty_shapes(self):
        for m, n, k in ((17, 19, 13), (33, 7, 0), (0, 19, 3), (17, 0, 3), (1, 1, 1)):
            for bm, bn in ((16, 64), (32, 32), (64, 16)):
                if n > bn: continue
                s = Schedule(matrix_engine='sme', tile=(bm, bn, 16), reduction_unroll=2,
                             outline_tiles=True, output_layout='strided', tile_group=(2, 2))
                p = lower_sme(kernel(m, n, k), s, TARGET)
                tile_regions(p)
                for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(p)
                if m and not n:
                    self.assertTrue(any(i.op.startswith('arm_store') for i in operations(p.body)))
                    self.assertFalse(any(i.op == 'arm_za_read' for i in operations(p.body)))

    @unittest.skipUnless(importlib.util.find_spec('llvmlite'), 'optional LLVM verifier')
    def test_llvm_verifies(self):
        import llvmlite.binding as llvm
        for shape in ((17, 19, 13), (17, 33, 13), (17, 0, 3), (1, 1, 1)):
            s = Schedule(matrix_engine='sme', tile=(16, 64, 32), outline_tiles=True, output_layout='strided')
            llvm.parse_assembly(ArmLLVMEmitter().emit(lower_sme(kernel(*shape, masked=True), s, TARGET))).verify()

    def test_reject_cross_row_and_partial_row_reductions(self):
        a, b = input_tensor('a', (32, 4)), input_tensor('b', (4, 32))
        z = a @ b
        for output in (z.sum(0), z + z.sum(1), z.max(1, True).sum(0)):
            with self.assertRaises(NotImplementedError):
                lower_sme(Kernel('invalid', output), Schedule(matrix_engine='sme'), TARGET)
        with self.assertRaisesRegex(NotImplementedError, 'complete row'):
            lower_sme(kernel(17, 33, 13), Schedule(matrix_engine='sme', tile_order='column-major'), TARGET)

    def test_reduced_vector_and_reassociated_contract(self):
        a, b = input_tensor('a', (17, 13)), input_tensor('b', (13, 19))
        row_bias = input_tensor('row_bias', (17,))
        z = a @ b
        graph = Kernel('row_vector', (z.sum(1, order='reassociated') + row_bias, z.min(1)))
        p = lower_sme(graph, Schedule(matrix_engine='sme'), TARGET)
        for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(p)

    def test_conditional_closure_rejects_missing_branch_value(self):
        p = lower_sme(kernel(17, 19, 13), Schedule(matrix_engine='sme', outline_tiles=True), TARGET)
        region = tile_regions(p)[0]
        condition = next(i for i in operations(region.body) if i.op == 'if_value')
        condition.args = (condition.args[0], Value('unbound', 'vf32'), condition.args[2])
        with self.assertRaisesRegex(ValueError, 'unbound SME conditional'):
            tile_regions(p)

    def test_vector_group_and_branch_scope(self):
        p = lower_sme(kernel(17, 33, 13), Schedule(matrix_engine='sme', tile=(16, 64, 32),
                                                  outline_tiles=True), TARGET)
        region = tile_regions(p)[0]
        group = next(i for i in operations(region.body) if i.op == 'if_values')
        self.assertEqual(len(group.attrs['results']), 2)
        for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(p)
        count = len(group.attrs['results'])
        values = list(group.args)
        values[1 + count] = values[1]
        group.args = tuple(values)
        with self.assertRaisesRegex(ValueError, 'unbound SME conditional branch'):
            tile_regions(p)

    def test_existing_discovery_finds_fusion_without_a_switch(self):
        from aks import plan_schedules
        from aks.runtime import Compiler
        compiler = Compiler.__new__(Compiler)
        compiler.identity = {'triple': 'aarch64-linux-gnu', 'version': 'BiSheng LLVM 17.0.6'}
        for backend in ('llvm', 'c'):
            for space in ('basic', 'resource-aware'):
                plan = plan_schedules(kernel(17, 19, 13), compiler=compiler, target=TARGET,
                                      backend=backend, search_space=space)
                self.assertTrue(plan.configurations)
                self.assertEqual({c.schedule.matrix_engine for c in plan.configurations}, {'sme', 'sve'})
                from types import SimpleNamespace
                from aks.sme_buffered_rows import can_buffer_rows
                self.assertTrue(all(c.schedule.tile[1] >= 19 or can_buffer_rows(SimpleNamespace(schedule=c.schedule))
                                    for c in plan.configurations if c.schedule.matrix_engine == 'sme'))
                self.assertFalse(plan.report['compilation_performed'])
                self.assertFalse(plan.report['performance_predicted'])
                # Both buffered SME and the existing SVE path handle wide rows.
                fallback = plan_schedules(kernel(17, 65, 13), compiler=compiler, target=TARGET,
                                          backend=backend, search_space=space)
                self.assertEqual({c.schedule.matrix_engine for c in fallback.configurations}, {'sme', 'sve'})
                scalar = plan_schedules(kernel(17, 65, 13), compiler=compiler,
                                        target=Target('aarch64-linux-gnu'), backend=backend,
                                        search_space=space)
                self.assertEqual({c.schedule.matrix_engine for c in scalar.configurations}, {'scalar'})


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME allocation')
class RowNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temporary = tempfile.TemporaryDirectory()
        retained = os.environ.get('AKS_TEST_ARTIFACTS')
        cls.compiler = Compiler(cache_dir=str(Path(retained) / 'sme-row') if retained else cls.temporary.name)
        cls.target = Target.host()
        cls.lanes = cls.target.sme_bits // 32
        cls.rng = np.random.default_rng(7816)

    @classmethod
    def tearDownClass(cls): cls.temporary.cleanup()

    def check(self, shape, *, masked=False, grid=(1, 2), outline=False, special=False):
        m, n, k = shape
        graph = kernel(m, n, k, masked=masked)
        inputs = {name: self.rng.normal(size=size).astype('f4') for name, size in
                  (('a', (m, k)), ('b', (k, n)), ('bias', (n,)), ('previous', (m, 1)))}
        inputs['neg_inf'] = np.array(-np.inf, 'f4')
        inputs['a'] = inputs['a'][:, ::-1]
        inputs['b'] = inputs['b'][::-1, ::-1]
        inputs['bias'] = inputs['bias'][::-1]
        if masked:
            mask = self.rng.random((m, n)) > .2
            if m: mask[0] = False
            inputs['mask'] = mask[:, ::-1]
            if m: inputs['previous'][0] = -np.inf
        if special and m and n:
            inputs['bias'][0] = np.nan
        s = Schedule(matrix_engine='sme', tile=(self.lanes * grid[0], self.lanes * grid[1], 16),
                     reduction_unroll=2 if grid[0] > 1 else 1, outline_tiles=outline, output_layout='strided')
        for backend in ('llvm', 'c'):
            exe = self.compiler.build(graph, backend=backend, schedule=s)
            owners, outputs = [], []
            for output in graph.outputs:
                owner = np.full(tuple(2 * d + 2 for d in output.shape), 12345, 'f4')
                view = owner[tuple(slice(1, -1, 2) for _ in output.shape)]
                owners.append(owner)
                outputs.append(view[..., ::-1])
            work = np.full(exe.workspace_bytes + 128, 165, 'u1')
            for replay in range(2):
                if replay: inputs['a'] *= .5
                with np.errstate(all='ignore'):
                    expected = graph.interpret(**inputs)
                exe(**inputs, outputs=outputs, workspace=work[64:-64])
                for actual, reference, owner in zip(outputs, expected, owners):
                    np.testing.assert_allclose(actual, reference, atol=8e-5, rtol=8e-5, equal_nan=True)
                    np.testing.assert_array_equal(owner[::2], 12345)
                    np.testing.assert_array_equal(owner[-1], 12345)
                    if owner.ndim == 2:
                        np.testing.assert_array_equal(owner[:, ::2], 12345)
                        np.testing.assert_array_equal(owner[:, -1], 12345)
                np.testing.assert_array_equal(work[:64], 165)
                np.testing.assert_array_equal(work[-64:], 165)

    def test_softmax_masks_views_and_replay(self):
        for shape in ((17, 19, 13), (33, 31, 37), (1, 1, 1)):
            self.check(shape, masked=True)

    def test_grid_outlined_and_zero_dimensions(self):
        for shape in ((33, 19, 13), (17, 7, 0), (17, 0, 3), (0, 19, 3)):
            self.check(shape, grid=(2, 2), outline=True)

    def test_nan_propagation(self):
        self.check((17, 19, 13), masked=True, outline=True, special=True)

    def test_grouped_full_vectors_and_partial_tail(self):
        for n in (32, 33, 64):
            self.check((17, n, 13), masked=True, grid=(1, 4), outline=True)
        self.check((17, 33, 13), masked=True, grid=(1, 4), outline=True, special=True)


if __name__ == '__main__': unittest.main()
