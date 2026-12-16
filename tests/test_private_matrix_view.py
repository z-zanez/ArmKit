"""Private matrix addresses retain layout conversion and snapshot semantics."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, arange, for_loop, gather, input_tensor, scatter
from aks.private_matrix_view import plan
from aks.region_sme import lower_region_sme
from test_auto_schedule import TARGET
from test_fp32_operand import driver
from test_region_sme import walk


def graph(dtype='f32', m=32, k=64, *, transposed_left=False, transposed_right=False,
          masked=False, half_state=False):
    size = m * k
    x = input_tensor('x', (4, m, k))
    initial = x.cast(dtype) if half_state else x
    offset = input_tensor('offset', (), 'i32')
    count = input_tensor('count', (), 'i32')

    def step(i, state, start):
        positions = arange(size) + start + i
        left = gather(state.reshape(4 * size), positions,
                      mask=(arange(size) % 7).ne(0) if masked else True, other=.125)
        left = left.reshape(k, m).T if transposed_left else left.reshape(m, k)
        right = gather(state.reshape(4 * size), positions + size,
                       mask=(arange(size) % 5).ne(0) if masked else True, other=-.125)
        right = right.reshape(m, k).T if transposed_right else right.reshape(k, m)
        if not half_state and dtype != 'f32':
            left, right = left.cast(dtype), right.cast(dtype)
        result = left @ right
        old = state.cast('f32') if half_state else state
        updated = scatter(old.reshape(4 * size), arange(m * m), result.reshape(m * m)).reshape(4, m, k)
        value = updated * .125 + old * .25
        return value.cast(dtype) if half_state else value

    return Kernel('private_matrix_view_' + dtype,
                  for_loop(count, initial, step, captures=(offset,)))


def context(output, source):
    result = driver(Kernel('view_proof', output), (source,))
    result.packed_read_operands, result.compact_operands = {}, {}
    return result


class PrivateMatrixViewTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_native_completed_effect_slice(self):
        import numpy as np
        from aks.assertions import after
        from aks.runtime import Compiler
        from aks.testing import guarded_copy,guarded_empty
        from aks import private_matrix_view
        x=input_tensor('x',(4,17,19))
        offset=input_tensor('offset',(),'i32')
        count=input_tensor('count',(),'i32')
        token=input_tensor('token',(),'i32')
        def step(i,state,start,effect):
            positions=arange(323)+start+i
            a=after(effect,gather(state.reshape(1292),positions)).reshape(17,19)
            b=after(effect,gather(state.reshape(1292),positions+323)).reshape(19,17)
            return scatter(state.reshape(1292),arange(289),(a@b).reshape(289)).reshape(4,17,19)
        graph=Kernel('completed_effect_slice',for_loop(count,x,step,captures=(offset,token)))
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'completed-effect-slice')
        schedule=Schedule(matrix_engine='sme',tile=(16,32,32),workspace_reuse=True,state_rotation=True)
        for backend in ('c','llvm'):
            with patch.object(private_matrix_view,'plan',return_value=None):
                before=compiler.build(graph,backend=backend,schedule=schedule).native(compiler)
            after_exe=compiler.build(graph,backend=backend,schedule=schedule).native(compiler)
            data=guarded_copy(np.random.default_rng(88).normal(0,.025,x.shape).astype('f4'))
            controls=[guarded_copy(np.array(v,'i4')) for v in (0,0,7)]
            outputs=[guarded_empty(x.shape,'f4') for _ in range(2)]
            scratch=[guarded_empty(e.workspace_bytes,'u1') for e in (before,after_exe)]
            calls=[e.prepare(x=data.array,offset=controls[0].array,count=controls[1].array,
                token=controls[2].array,outputs=(out.array,),workspace=ws.array)
                for e,out,ws in zip((before,after_exe),outputs,scratch)]
            for start,trips in ((0,0),(0,1),(-7,2),(950,2),(2147483640,1)):
                controls[0].array[...],controls[1].array[...]=start,trips
                for ws in scratch:ws.array.fill(173)
                for call in calls:call()
                np.testing.assert_array_equal(outputs[0].array.view('u4'),outputs[1].array.view('u4'))
                expected=graph.interpret(x=data.array,offset=controls[0].array,
                    count=controls[1].array,token=controls[2].array)[0]
                np.testing.assert_allclose(outputs[1].array,expected,rtol=3e-5,atol=3e-6)
                for g in (data,*controls,*scratch,*outputs):g.check()

    def test_completed_scalar_effect_around_flat_gather(self):
        from aks.assertions import after
        source = input_tensor('source', (4, 17, 19))
        token = input_tensor('effect', (), 'i32')
        flat = gather(source.reshape(1292), arange(323))
        view = after(token, flat).reshape(17, 19)
        lowerer = context(view, source)
        from aks.lowering import Lowerer
        lowerer.completed_capture_effect = lambda n: Lowerer.completed_capture_effect(lowerer, n)
        self.assertIsNone(plan(lowerer, view.T))
        lowerer.materialized[token] = (8192, 'i32')
        selected = plan(lowerer, view.T)
        self.assertIsNotNone(selected)
        self.assertIs(selected.source, source)
        self.assertTrue(selected.transposed)
        lowerer.filling_materialized.add(token)
        self.assertIsNone(plan(lowerer, view.T))

    def test_proof_orientation_storage_masks_and_effects(self):
        from aks.assertions import after, assertion
        from aks.ir import as_tensor
        source = input_tensor('source', (4, 17, 19))
        positions = arange(323) + input_tensor('offset', (), 'i32')
        view = gather(source.reshape(1292), positions).reshape(17, 19)
        lowerer = context(view, source)
        selected = plan(lowerer, view.T.cast('bf16'))
        self.assertIs(selected.source, source)
        self.assertEqual(selected.shape, (17, 19))
        self.assertTrue(selected.transposed)
        self.assertTrue(selected.convert)
        self.assertIsNone(plan(lowerer, gather(source.reshape(1292), positions * 2).reshape(17, 19)))
        self.assertIsNone(plan(lowerer, gather(source.reshape(1292), positions,
            mask=(arange(323) % 2).eq(0)).reshape(17, 19)))
        check = assertion(as_tensor(0, 'i32'), as_tensor(False, 'bool'), 'check', 'slice')
        self.assertIsNone(plan(lowerer, gather(source.reshape(1292), after(check, positions)).reshape(17, 19)))
        lowerer.materialized[source] = (0, 'bf16')
        self.assertIsNone(plan(lowerer, view))
        lowerer.materialized[source] = (0, 'f32')
        lowerer.filling_materialized.add(source)
        self.assertIsNone(plan(lowerer, view))

    def test_address_provenance_and_retained_za_conversion(self):
        for dtype in ('f32', 'f16', 'bf16'):
            for left, right in ((False, False), (False, True), (True, False), (True, True)):
                kernel = graph(dtype, transposed_left=left, transposed_right=right)
                schedule = Schedule(matrix_engine='sme', workspace_reuse=True, state_rotation=True,
                                    bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                program = lower_region_sme(kernel, schedule, TARGET)
                instructions = tuple(walk(program.body))
                self.assertTrue(any(i.attrs.get('private_slice_address') for i in instructions))
                self.assertTrue(any(i.attrs.get('private_slice_fallback') for i in instructions))
                self.assertIsNotNone(program.workspace_plan)
                needs_conversion = not left or right
                operation = 'arm_za_workspace_load_horizontal' if dtype == 'f32' else 'arm_za_write_i32'
                self.assertEqual(any(i.op == operation for i in instructions), needs_conversion)

    def test_masked_consumers_keep_previous_lowering(self):
        from aks.arm_codegen import ArmCEmitter
        for dtype in ('f32', 'bf16'):
            kernel = graph(dtype, masked=True)
            schedule = Schedule(matrix_engine='sme', workspace_reuse=True, state_rotation=True,
                                bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
            with patch('aks.private_matrix_view.plan', return_value=None):
                before = lower_region_sme(kernel, schedule, TARGET)
            after = lower_region_sme(kernel, schedule, TARGET)
            self.assertEqual(ArmCEmitter().emit(before), ArmCEmitter().emit(after))

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_native_c_llvm_bounds_tail_rotation_and_old_state(self):
        import numpy as np
        from aks import bfloat16_dtype, private_matrix_view
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'private-matrix-view'
        compiler = Compiler(cache_dir=root)
        rng = np.random.default_rng(11205)
        cases = [(dtype, half, 17, 19) for dtype, half in
                 [('f32', False), ('f16', False), ('bf16', False), ('f16', True), ('bf16', True)]]
        small = [('f32', False, m, k) for m, k in ((2, 3), (4, 8), (8, 8))]
        cases = small if os.environ.get('AKS_VIEW_SMALL_ONLY') == '1' else cases + small
        for dtype, half_state, m, k in cases:
            for backend in ('c', 'llvm'):
                for left, right in ((False, False), (False, True), (True, False), (True, True)):
                    with self.subTest(dtype=dtype, half_state=half_state, backend=backend, left=left, right=right):
                        kernel = graph(dtype, m, k, transposed_left=left,
                                       transposed_right=right, half_state=half_state)
                        schedule = Schedule(matrix_engine='sme', workspace_reuse=True, state_rotation=True,
                            bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                        with patch.object(private_matrix_view, 'plan', return_value=None):
                            before = compiler.build(kernel, backend=backend, schedule=schedule).native(compiler)
                        chosen, original = [], private_matrix_view.plan

                        def track(*args):
                            result = original(*args)
                            if result is not None:
                                chosen.append(result.shape)
                            return result

                        with patch.object(private_matrix_view, 'plan', track):
                            after = compiler.build(kernel, backend=backend, schedule=schedule).native(compiler)
                        self.assertTrue(chosen)
                        storage = (bfloat16_dtype() if dtype == 'bf16' else 'f2') if half_state else 'f4'
                        data = guarded_copy(rng.normal(0, .025, (4, m, k)).astype('f4'))
                        offset, count = guarded_copy(np.array(0, 'i4')), guarded_copy(np.array(1, 'i4'))
                        outputs = [guarded_empty(data.array.shape, storage) for _ in range(2)]
                        scratch = [guarded_empty(e.workspace_bytes, 'u1') for e in (before, after)]
                        calls = [e.prepare(x=data.array, offset=offset.array, count=count.array,
                            outputs=(out.array,), workspace=ws.array)
                            for e, out, ws in zip((before, after), outputs, scratch)]
                        for first, trips in ((0, 0), (0, 1), (7, 3), (-8, 2), (3 * m * k + 6, 1),
                                             (-2147483648, 1), (2147483640, 2)):
                            offset.array[...], count.array[...] = first, trips
                            data.array[...] = rng.normal(0, .025, data.array.shape)
                            for ws in scratch:
                                ws.array.fill(173)
                            for call in calls:
                                call()
                            bits = 'u2' if half_state else 'u4'
                            np.testing.assert_array_equal(outputs[0].array.view(bits), outputs[1].array.view(bits))
                            expected = kernel.interpret(x=data.array, offset=offset.array, count=count.array)[0]
                            np.testing.assert_allclose(outputs[1].array.astype('f4'), expected.astype('f4'),
                                                       rtol=.01 if half_state else 3e-5, atol=3e-6)
                            for guard in (data, offset, count, *outputs, *scratch):
                                guard.check()


if __name__ == '__main__':
    unittest.main()
