"""Flattened row expressions preserve crossing lanes and ordered evaluation."""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, arange, for_loop, input_tensor, scatter
from aks.assertions import after, assertion
from aks.ir import as_tensor
from aks import reshape_vectors
from aks.sve_reduction import SVEReductionLowerer
from aks.vector_phases import walk
from test_auto_schedule import TARGET, offline_compiler


def fixture(rows, columns, dtype='f32'):
    x = input_tensor('x', (rows * columns,), dtype)
    z = input_tensor('z', (rows, 1), dtype)
    count = input_tensor('count', (), 'i32')
    flag = input_tensor('flag', (), 'bool')

    def body(i, state, factor, enabled):
        token = assertion(as_tensor(0, 'i32'), enabled, 'reshape input', 'reshape')
        value = state.reshape(rows, columns)
        value = value * .125 + (factor * .01).exp() if dtype == 'f32' else value * 3 + factor
        flat = after(token, value).reshape(rows * columns)
        return scatter(state, arange(rows * columns), flat)

    return Kernel('row_contained_reshape', for_loop(count, x, body, captures=(z, flag)))


class ReshapeVectorTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('llvmlite'), 'LLVM bindings required')
    def test_flattened_input_checks_only_merged_strides_and_emits_one_load(self):
        from aks.arm import lower_sve
        from aks.arm_codegen import VectorLLVMEmitter, VectorCEmitter
        from llvmlite import binding
        binding.initialize_all_targets()
        binding.initialize_all_asmprinters()
        machine = binding.Target.from_triple(TARGET.triple).create_target_machine(features='+sve')
        for dtype, intrinsic in (('f32', 'svld1_f32'), ('i32', 'svld1_s32'),
                                 ('i8', 'svld1sb_s32'), ('u8', 'svld1ub_s32'),
                                 ('f16', 'svld1uh_u32'), ('bf16', 'svld1uh_u32')):
            with self.subTest(dtype=dtype):
                x = input_tensor('x', (3, 5, 1, 7), dtype)
                graph = Kernel('flat', x.reshape(3, 35))
                sched = Schedule(matrix_engine='sve', tile=(1, 16, 1))
                driver = SVEReductionLowerer(graph, sched, TARGET)
                body = []
                reshape_vectors.lower(driver, graph.outputs[0], (driver.value('i64'), driver.value('i64')),
                                      1, driver.value('vpred'), body, {})
                self.assertEqual({i.attrs['slot'] for i in body if i.op == 'stride'}, {1, 3})
                branch = body[-1]
                loads = [i for i in branch.body[:branch.attrs['then_count']] if i.op == 'arm_gather']
                self.assertEqual(len(loads), 1)
                self.assertTrue(loads[0].attrs['unit_stride'])
                program = lower_sve(graph, sched, TARGET)
                self.assertIn(intrinsic, VectorCEmitter().emit(program))
                module = binding.parse_assembly(VectorLLVMEmitter().emit(program))
                module.verify()
                self.assertTrue(machine.emit_object(module))

    def test_row_guard_has_vector_and_original_scalar_paths(self):
        for width in (16, 17, 31, 64):
            x = input_tensor('x', (3, width))
            node = x.exp().reshape(3 * width)
            d = SVEReductionLowerer(Kernel('reshape', node),
                Schedule(matrix_engine='sve', tile=(1, 16, 1)), TARGET)
            body = []
            index = d.value('i64')
            pg = d.emit(body, 'arm_full_predicate', 'vpred')
            value = reshape_vectors.lower(d, node, (index,), 0, pg, body, {})
            self.assertIsNotNone(value)
            guard = body[-1]
            self.assertTrue(guard.attrs['reshape_row_guard'])
            self.assertEqual(guard.attrs['results'], (value,))
            self.assertTrue(any(i.op.startswith('arm_') for i in walk(guard.body[:guard.attrs['then_count']])))
            self.assertTrue(any(i.op == 'reduce' for i in walk(guard.body[guard.attrs['then_count']:])))

    def test_unqualified_axis_width_and_type_remain_unmodified(self):
        for width, dtype, axis in ((7, 'f32', 0), (32, 'f16', 0), (32, 'f32', -1)):
            x = input_tensor('x', (3, width), dtype)
            node = (x + x).reshape(3 * width)
            d = SVEReductionLowerer(Kernel('reshape', node),
                Schedule(matrix_engine='sve', tile=(1, 16, 1)), TARGET)
            body = []
            pg = d.value('vpred')
            self.assertIsNone(reshape_vectors.lower(d, node, (d.value('i64'),), axis, pg, body, {}))
            self.assertFalse(body)

    def test_ordered_loop_emits_both_backends(self):
        compiler = offline_compiler()
        for backend in ('c', 'llvm'):
            graph = fixture(3, 64)
            observed = []
            original = reshape_vectors.lower
            def track(*args):
                result = original(*args)
                if result is not None:
                    observed.append(result)
                return result
            with patch.object(reshape_vectors, 'lower', track):
                compiler._source(graph, backend,
                    Schedule(matrix_engine='sve', tile=(1, 16, 1), workspace_reuse=True), TARGET)
            self.assertTrue(observed)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker required')
class ReshapeVectorNativeTests(unittest.TestCase):
    def test_flattened_input_rebinds_contiguous_and_noncontiguous_views(self):
        import numpy as np
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'reshape-vector-cache')
        x = input_tensor('x', (3, 5, 7))
        graph = Kernel('flat_input', x.reshape(3, 35))
        base = np.arange(3 * 5 * 7, dtype='f4').reshape(3, 5, 7)
        for backend in ('c', 'llvm'):
            exe = compiler.build(graph, backend=backend, schedule=Schedule(
                matrix_engine='sve', tile=(1, 16, 1))).native(compiler)
            for values in (base, base[::-1], base[:, ::-1], base[:, :, ::-1],
                           np.broadcast_to(base[:, :, :1], base.shape)):
                out = np.empty((3, 35), dtype='f4')
                exe.prepare(x=values, outputs=(out,), workspace=np.empty(exe.workspace_bytes, 'u1'))()
                np.testing.assert_array_equal(out, values.reshape(3, 35))

    def test_replay_crossing_rows_tails_strides_and_special_values(self):
        import numpy as np
        from aks.assertions import KernelAssertionError
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'reshape-vector-cache')
        rng = np.random.default_rng(202611021)
        observed = []
        original = reshape_vectors.lower
        def track(*args):
            result = original(*args)
            if result is not None:
                observed.append(result)
            return result
        for dtype in ('f32', 'i32'):
            for width in (16, 17, 31, 64):
                graph = fixture(3, width, dtype)
                arrays = [guarded_copy(rng.normal(0, .1, 3*width).astype('f4')),
                          guarded_copy(rng.normal(0, .1, (3, 1)).astype('f4'))] if dtype == 'f32' else [
                          guarded_copy(np.arange(3*width, dtype='i4')-20),
                          guarded_copy(np.arange(3, dtype='i4').reshape(3, 1))]
                x, z = arrays
                steps = guarded_copy(np.array(0, 'i4'))
                enabled = guarded_copy(np.array(True, '?'))
                for backend in ('c', 'llvm'):
                    with patch.object(reshape_vectors, 'lower', track):
                        exe = compiler.build(graph, backend=backend, schedule=Schedule(
                            matrix_engine='sve', tile=(1, 16, 1), workspace_reuse=True, state_rotation=True)).native(compiler)
                    out = guarded_empty((3*width,), 'f4' if dtype == 'f32' else 'i4')
                    scratch = guarded_empty(exe.workspace_bytes, 'u1')
                    bindings = dict(x=x.array[::-1], z=z.array, count=steps.array, flag=enabled.array)
                    call = exe.prepare(**bindings, outputs=(out.array,), workspace=scratch.array)
                    for n in (0, 1, 3):
                        steps.array[...] = n
                        scratch.array.fill(0xa5)
                        before = x.array.copy()
                        call()
                        expected = graph.interpret(**bindings)[0]
                        if dtype == 'f32':
                            np.testing.assert_allclose(out.array, expected, rtol=3e-6, atol=3e-7)
                        else:
                            np.testing.assert_array_equal(out.array, expected)
                        np.testing.assert_array_equal(x.array, before)
                        for item in (*arrays, steps, enabled, out, scratch):
                            item.check()
                    if dtype == 'f32':
                        x.array[:3] = [np.nan, np.inf, -np.inf]
                        z.array[0, 0] = np.nan
                        call()
                        with np.errstate(invalid='ignore'):
                            np.testing.assert_allclose(out.array, graph.interpret(**bindings)[0],
                                rtol=3e-6, atol=3e-7, equal_nan=True)
                        x.array[...] = rng.normal(0, .1, x.array.shape)
                        z.array[...] = rng.normal(0, .1, z.array.shape)
                    enabled.array[...] = False
                    out.array.fill(7)
                    with self.assertRaises(KernelAssertionError):
                        call()
                    np.testing.assert_array_equal(out.array, np.full(out.array.shape, 7, out.array.dtype))
                    enabled.array[...] = True
                    for item in (*arrays, steps, enabled, out, scratch):
                        item.check()
        self.assertTrue(observed)


if __name__ == '__main__':
    unittest.main()
