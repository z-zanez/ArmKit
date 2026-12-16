"""General affine reads, numerical contracts, and common-field partitioning."""
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.interpreter import interpret
from aks.partition import partition
from aks.sve_affine_reads import eligible
from aks.transforms import common_subexpressions
from stencil_cases import DTYPES, KINDS, make_kernel, values


SCHEDULE = Schedule(matrix_engine='sve', tile=(1, 16, 1))
TARGET = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)


class StencilCompilationTests(unittest.TestCase):
    def test_scratch_free_typed_reads(self):
        for dtype in DTYPES[1:]:
            for kind in (*KINDS, 'dilated'):
                shape = (5, 9, 33) if kind == 'laplace3d' else (17, 33)
                kernel = make_kernel(kind, dtype, shape)
                self.assertTrue(eligible(kernel, SCHEDULE))
                program = lower_sve(kernel, SCHEDULE, TARGET)
                self.assertEqual(program.workspace_bytes, 0)
                self.assertFalse(program.preparations)

    def test_unrelated_programs_keep_existing_dispatch(self):
        a = input_tensor('a', (33, 65), 'f32')
        for result in (a * 2 + 1, a.sum(0), a.exp(), a[::2, ::2]):
            self.assertFalse(eligible(Kernel('control', result), SCHEDULE))
        symbolic = input_tensor('symbolic', ('M', 'N'), 'f32')
        self.assertFalse(eligible(Kernel('symbolic', symbolic + symbolic[:, ::-1]), SCHEDULE))

    def test_reuse_policy_is_based_on_overlap(self):
        from aks.neighborhood_reuse import row_reuse
        for dtype in DTYPES[1:]:
            dense = make_kernel('box', dtype, (35, 81))
            self.assertEqual(row_reuse(dense) is not None, dtype != 'i8')
            for kind in ('heat', 'sparse', 'variable', 'coupled'):
                self.assertIsNone(row_reuse(make_kernel(kind, dtype, (35, 81))))

    def test_partition_keeps_fields_halos_and_shared_children(self):
        for dtype in DTYPES:
            for kind in (*KINDS, 'dilated'):
                shape = (12, 24, 65) if kind == 'laplace3d' else (48, 65)
                kernel = make_kernel(kind, dtype, shape)
                for axis in (0, 1):
                    schedule = replace(SCHEDULE, threads=4, task_axis=axis,
                                       task_rows=shape[axis] // 4)
                    plan = partition(kernel, schedule)
                    self.assertEqual(len({task.kernel.digest for task in plan.tasks}),
                                     1 if shape[axis] % 4 == 0 else 2)
                    arrays = values(kernel)
                    expected, = interpret(kernel, arrays)
                    actual = np.empty_like(expected)
                    for task in plan.tasks:
                        self.assertEqual(len(task.bindings), len(kernel.inputs))
                        from aks.partition import _view_array
                        inputs = {}
                        for binding in task.bindings:
                            data = _view_array(binding.view, arrays)
                            if binding.axis is not None:
                                slices = [slice(None)] * data.ndim
                                slices[binding.axis] = slice(binding.start, binding.stop)
                                data = data[tuple(slices)]
                            inputs[binding.name] = data
                        output, = interpret(task.kernel, inputs)
                        plan.output_view(actual, task)[:] = output
                    np.testing.assert_array_equal(actual, expected)

    def test_default_reuse_requires_verified_cache_capacity(self):
        from aks.auto_schedule import _default_seeds
        from aks.neighborhood_reuse import cache_resident
        for dtype in ('f32', 'f16', 'bf16'):
            for shape in ((129, 513), (257, 199), (1024, 1024), (769, 1009)):
                kernel = make_kernel('box', dtype, shape, cast_before=True)
                with patch('aks.cache_locality.private_l2_bytes', return_value=786432):
                    fits = cache_resident(kernel, TARGET)
                    first = next(_default_seeds(kernel, TARGET, 'llvm')).schedule
                    self.assertEqual(first.tile[0], 2 if fits else 1)
                with patch('aks.cache_locality.private_l2_bytes', return_value=None):
                    self.assertEqual(next(_default_seeds(kernel, TARGET, 'llvm')).schedule.tile[0], 1)

    def test_partition_mixed_positive_steps(self):
        for dtype in DTYPES:
            a = input_tensor('a', (41, 63), dtype)
            compute = 'i32' if dtype == 'i8' else ('f32' if dtype in ('f16', 'bf16') else dtype)
            v = a.cast(compute)
            kernel = Kernel('mixed_steps', v[1:40:2, 1:62:2] + v[2:22, 2:33])
            arrays = values(kernel, layout='reverse')
            expected, = interpret(kernel, arrays)
            for axis in (0, 1):
                plan = partition(kernel, replace(SCHEDULE, threads=4, task_axis=axis))
                actual = np.empty_like(expected)
                from aks.partition import _view_array
                for task in plan.tasks:
                    inputs = {}
                    for binding in task.bindings:
                        data = _view_array(binding.view, arrays)
                        indices = [slice(None)] * data.ndim
                        indices[binding.axis] = slice(binding.start, binding.stop)
                        inputs[binding.name] = data[tuple(indices)]
                    plan.output_view(actual, task)[:] = interpret(task.kernel, inputs)[0]
                np.testing.assert_array_equal(actual, expected)

    def test_factored_weighted_normalization(self):
        from aks.weighted_neighborhood import linear_terms
        a = input_tensor('a', (18, 66), 'f64')
        c = input_tensor('c', (), 'f64')
        result = c * (a[:-2, 1:-1] + a[2:, 1:-1] - a[1:-1, 1:-1] * 2)
        terms = linear_terms(result)
        self.assertEqual(len(terms), 3)
        normalized = terms[0][0] * terms[0][1]
        for coefficient, node in terms[1:]:
            normalized = normalized + coefficient * node
        arrays = dict(a=np.arange(18*66, dtype='f8').reshape(18, 66), c=np.array(.125))
        np.testing.assert_array_equal(interpret(Kernel('a', result), arrays)[0],
                                      interpret(Kernel('b', normalized), arrays)[0])

    def test_shared_widening_moves_to_input_views(self):
        from aks.view_demand import propagate_storage_casts
        for dtype in ('f16', 'bf16', 'i8'):
            kernel = make_kernel('box', dtype, (5, 19), cast_before=True)
            rewritten = common_subexpressions(kernel)
            self.assertTrue(eligible(rewritten, SCHEDULE))
            self.assertEqual(lower_sve(rewritten, SCHEDULE, TARGET).workspace_bytes, 0)
            self.assertEqual(common_subexpressions(rewritten).digest, rewritten.digest)
            arrays = values(kernel, layout='reverse')
            np.testing.assert_array_equal(interpret(kernel, arrays)[0], interpret(rewritten, arrays)[0])
            a = input_tensor('a', (7, 21), dtype)
            widened = a.cast('i32' if dtype == 'i8' else 'f32')
            for outputs in ((widened, widened[1:-1, 1:-1]),
                            (widened + 1, widened[1:-1, 1:-1])):
                retained = Kernel('retained', outputs)
                self.assertIs(propagate_storage_casts(retained), retained)

    def test_partition_exposes_shared_widening_before_halo_analysis(self):
        from aks.partition import _view_array
        for dtype in ('f16', 'bf16', 'i8'):
            for kind in ('heat', 'box', 'coupled'):
                kernel = make_kernel(kind, dtype, (19, 65), cast_before=True)
                arrays = values(kernel)
                expected, = interpret(kernel, arrays)
                for axis in (0, 1):
                    plan = partition(kernel, replace(SCHEDULE, threads=4, task_axis=axis))
                    self.assertIs(plan.kernel, kernel)
                    actual = np.empty_like(expected)
                    for task in plan.tasks:
                        self.assertEqual(len(task.bindings), len(kernel.inputs))
                        inputs = {}
                        for binding in task.bindings:
                            value = _view_array(binding.view, arrays)
                            if binding.axis is not None:
                                slices = [slice(None)] * value.ndim
                                slices[binding.axis] = slice(binding.start, binding.stop)
                                value = value[tuple(slices)]
                            inputs[binding.name] = value
                        plan.output_view(actual, task)[:] = interpret(task.kernel, inputs)[0]
                    np.testing.assert_array_equal(actual, expected)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires allocated LX2')
class NativeStencilTests(unittest.TestCase):
    def setUp(self):
        from aks.runtime import Compiler
        self.compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'stencil-cache')

    def test_partitioned_multifield_and_three_dimensional(self):
        from aks.pool import NativePool
        affinity = os.sched_getaffinity(0)
        try:
            with NativePool(4, compiler=self.compiler) as pool:
                for dtype in DTYPES:
                    for kind in ('variable', 'coupled', 'laplace3d', 'dilated'):
                        shape = (9, 13, 33) if kind == 'laplace3d' else (19, 65)
                        kernel = make_kernel(kind, dtype, shape)
                        arrays = values(kernel, layout='reverse')
                        expected, = interpret(kernel, arrays)
                        for backend in ('llvm', 'c'):
                            binary = self.compiler.build(kernel, backend=backend,
                                schedule=replace(SCHEDULE, threads=4), target=pool.target, pool=pool)
                            np.testing.assert_array_equal(binary(**arrays)[0], expected)
        finally:
            os.sched_setaffinity(0, affinity)

    def test_cast_placement_and_strided_output(self):
        for dtype in ('f16', 'bf16', 'i8'):
            for cast_before in (False, True):
                kernel = make_kernel('heat', dtype, (7, 19), cast_before=cast_before)
                arrays = values(kernel, layout='step')
                expected, = interpret(kernel, arrays)
                for backend in ('llvm', 'c'):
                    binary = self.compiler.build(kernel, backend=backend,
                        schedule=replace(SCHEDULE, output_layout='strided'), target=Target.host())
                    storage = np.full((7, 41), 12345, dtype=expected.dtype)
                    output = storage[:, 1:39:2][:, ::-1]
                    binary.prepare(**arrays, outputs=(output,))()
                    np.testing.assert_array_equal(output, expected)
                    np.testing.assert_array_equal(storage[:, ::2], 12345)

    def test_new_neighborhoods_and_row_tails(self):
        for dtype in DTYPES:
            for kind, shape in (('dilated', (5, 19)), ('box3d', (3, 5, 17)),
                                ('box', (5, 64)), ('heat', (0, 19))):
                kernel = make_kernel(kind, dtype, shape)
                arrays = values(kernel)
                expected, = interpret(kernel, arrays)
                for backend in ('llvm', 'c'):
                    tile = (1, 32, 1) if dtype == 'f64' else (2, 64, 1)
                    binary = self.compiler.build(kernel, backend=backend,
                        schedule=replace(SCHEDULE, tile=tile), target=Target.host())
                    np.testing.assert_array_equal(binary(**arrays)[0], expected)

    def test_native_time_stepping_and_low_precision_storage(self):
        from aks.loop import Loop, LoopCall
        from aks.pool import NativePool
        affinity = os.sched_getaffinity(0)
        try:
            with NativePool(1, compiler=self.compiler) as pool:
                for dtype in DTYPES:
                    original = make_kernel('heat', dtype, (7, 19))
                    result = original.outputs[0].cast(dtype)
                    kernel = Kernel('stored_heat', result)
                    for backend in ('llvm', 'c'):
                        tile = (1, 32, 1) if dtype == 'f64' else (2, 64, 1)
                        binary = self.compiler.build(kernel, backend=backend,
                            schedule=replace(SCHEDULE, tile=tile, output_layout='strided'),
                            target=pool.target)
                        a = values(kernel)['a']
                        b = np.zeros_like(a)
                        a[0, :] = a[-1, :] = 0
                        a[:, 0] = a[:, -1] = 0
                        expected = a.copy()
                        for _ in range(6):
                            next_value = np.zeros_like(expected)
                            next_value[1:-1, 1:-1] = interpret(kernel, {'a': expected})[0]
                            expected = next_value
                        first = binary.prepare(a=a, outputs=(b[1:-1, 1:-1],))
                        second = binary.prepare(a=b, outputs=(a[1:-1, 1:-1],))
                        loop = pool.prepare_loop((Loop(0, 3, (LoopCall(first), LoopCall(second))),),
                                                 buffer_checks='native', dispatch='native')
                        loop()
                        np.testing.assert_array_equal(a.astype('f8'), expected.astype('f8'))
        finally:
            os.sched_setaffinity(0, affinity)

    def test_factored_sme(self):
        kernel = make_kernel('heat', 'f64', (32, 64))
        arrays = values(kernel)
        expected, = interpret(kernel, arrays)
        for backend in ('llvm', 'c'):
            binary = self.compiler.build(kernel, backend=backend,
                schedule=Schedule(matrix_engine='sme', tile=(8, 64, 1), math_mode='fast'),
                target=Target.host())
            np.testing.assert_allclose(binary(**arrays)[0], expected, rtol=2e-13, atol=2e-13)

    def test_wide_multi_field_reads(self):
        for dtype in ('f32', 'f16', 'bf16', 'i8'):
            kernel = make_kernel('coupled', dtype, (5, 769))
            arrays = values(kernel)
            expected, = interpret(kernel, arrays)
            for backend in ('llvm', 'c'):
                binary = self.compiler.build(kernel, backend=backend,
                    schedule=SCHEDULE, target=Target.host())
                np.testing.assert_array_equal(binary(**arrays)[0], expected)

    def test_public_jit_uses_optimized_path_without_tuning(self):
        from aks import DType, jit
        from examples.source_stencil import laplace2d, box_sum2d, reference
        for dtype in DTYPES:
            accumulation = 'i32' if dtype == 'i8' else ('f64' if dtype == 'f64' else 'f32')
            data = np.random.default_rng(981).normal(size=(19, 67)).astype(DType(dtype).numpy_name)
            for dense, expression in ((False, laplace2d), (True, box_sum2d)):
                for backend in ('llvm', 'c'):
                    with jit(expression, compiler=self.compiler, backend=backend) as function:
                        compiled = function.compile(data, accumulation)
                        self.assertTrue(all(s.matrix_engine == 'sve' for s in compiled.stage_schedules))
                        self.assertEqual(compiled.workspace_bytes, 0)
                        backing = np.repeat(data, 2, axis=1)
                        for source in (data, backing[:, ::2], data[:, ::-1]):
                            with compiled.prepare(source, accumulation) as call:
                                np.testing.assert_array_equal(call(), reference(source, accumulation, dense))

    def test_native_precision_and_special_values(self):
        from aks import DType
        for dtype in (*DTYPES, 'u8', 'i32'):
            a = input_tensor('a', (9, 23), dtype)
            result = ((a[:-2, 1:-1] + a[2:, 1:-1]) * 3
                      - (a[1:-1, :-2] + a[1:-1, 2:]))
            kernel = Kernel('native_precision', result)
            floating = DType(dtype).floating
            if floating:
                numbers = [0., -0., 1., -1., np.inf, -np.inf, np.nan, 1e-7, 65504.]
            else:
                limits = np.iinfo(DType(dtype).numpy_name)
                numbers = [limits.min, limits.max, 0, 1, 7, 31]
            data = np.resize(np.array(numbers, dtype=DType(dtype).numpy_name), (9, 46))[:, ::2]
            tile = (1, 32, 1) if dtype == 'f64' else (2, 64, 1)
            for backend in ('llvm', 'c'):
                binary = self.compiler.build(kernel, backend=backend,
                    schedule=replace(SCHEDULE, tile=tile), target=Target.host())
                for source in (data.copy(), data, data[:, ::-1]):
                    with np.errstate(invalid='ignore', over='ignore'):
                        expected, = interpret(kernel, {'a': source})
                    actual, = binary(a=source)
                    np.testing.assert_array_equal(actual.astype('f8') if floating else actual,
                                                  expected.astype('f8') if floating else expected)
                    if floating:
                        zero = expected == 0
                        np.testing.assert_array_equal(np.signbit(actual[zero]), np.signbit(expected[zero]))

    def test_public_jit_parallel_widened_inputs(self):
        from aks import DType, jit
        from aks.pool import NativePool
        from examples.source_stencil import laplace2d, box_sum2d, reference
        affinity = os.sched_getaffinity(0)
        try:
            with NativePool(4, compiler=self.compiler) as pool:
                for dtype in ('f16', 'bf16', 'i8'):
                    accumulation = 'i32' if dtype == 'i8' else 'f32'
                    data = np.random.default_rng(792).integers(-8, 9, (259, 515)).astype(DType(dtype).numpy_name)
                    for dense, expression in ((False, laplace2d), (True, box_sum2d)):
                        for backend in ('llvm', 'c'):
                            with jit(expression, compiler=self.compiler, backend=backend, pool=pool) as function:
                                compiled = function.compile(data, accumulation)
                                self.assertEqual(compiled.schedule.threads, 4)
                                self.assertEqual(compiled.workspace_bytes, 0)
                                with compiled.prepare(data, accumulation) as call:
                                    np.testing.assert_array_equal(call(), reference(data, accumulation, dense))
        finally:
            os.sched_setaffinity(0, affinity)


if __name__ == '__main__':
    unittest.main()
