"""Independent rows keep each scalar reduction's original operation order."""
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sve, lower_sme
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from test_auto_schedule import TARGET
from test_region_sme import walk
from test_consumer_materialization import recurrence


@contextmanager
def previous():
    with patch('aks.sve_row_interleave.lower', return_value=None), patch(
            'aks.sve_row_island_interleave.lower', return_value=None):
        yield


def schedule(dtype):
    return Schedule(matrix_engine='sme', workspace_reuse=True, state_rotation=True,
                    bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')


def graph(rows, width, kind='sum'):
    x = input_tensor('x', (rows, width))
    value = (x * .01).exp() if kind == 'exp' else x
    outputs = (value.sum(1, keepdims=True, order='ordered'), value.max(1, keepdims=True)) if kind == 'group' else value.sum(1, order='ordered')
    return Kernel('ordered_rows', outputs)


class RowInterleaveTests(unittest.TestCase):
    def test_nested_repair_regions_consume_before_next_row(self):
        from test_bounded_regions import recurrence as bounded, schedule as policy
        program = lower_sme(bounded(rows=32, width=64, kind='nested', matrix=True), policy(True), TARGET)
        self.assertTrue(any(i.attrs.get('interleave_order') == 'consume-row' for i in walk(program.body)))

    def test_completed_source_reads_do_not_disable_row_scheduling(self):
        from aks import kernel
        from aks.source_memory import buffer_input
        from test_region_epilogue import normalize_project
        program = lower_sme(kernel(normalize_project).trace(
            buffer_input('a', (17, 65)), buffer_input('b', (65, 65), 'bf16'),
            buffer_input('c', (65, 65), 'bf16'), buffer_input('output', (17, 65)),
            input_tensor('count', (), 'i32')), schedule('bf16'), TARGET)
        self.assertTrue(any(i.attrs.get('interleaved_reduction_rows') or
                            i.attrs.get('interleaved_island_rows') for i in walk(program.body)))

    def test_bounded_island_uses_private_interleaved_rows(self):
        from test_bounded_regions import recurrence as bounded, schedule as policy
        for matrix in (False, True):
            for rows in (2, 3, 17, 32):
                program = (lower_sme if matrix else lower_sve)(
                    bounded(rows=rows, width=65, matrix=matrix), policy(matrix), TARGET)
                self.assertTrue(any(i.attrs.get('interleaved_island_rows') for i in walk(program.body)))

    def test_actual_selection_in_vector_and_matrix_programs(self):
        from llvmlite import binding
        for rows, width in ((2, 32), (3, 33), (17, 65), (64, 128)):
            for kind in ('sum', 'group', 'exp'):
                program = lower_sve(graph(rows, width, kind), Schedule(matrix_engine='sve', tile=(1,16,1)), TARGET)
                self.assertTrue(any(i.attrs.get('interleaved_reduction_rows') for i in walk(program.body)))
                VectorCEmitter().emit(program)
                binding.parse_assembly(VectorLLVMEmitter().emit(program)).verify()
        program = lower_sme(recurrence('bf16'), schedule('bf16'), TARGET)
        self.assertTrue(any(i.attrs.get('interleaved_reduction_rows') for i in walk(program.body)))

    def test_single_row_and_short_rows_keep_original_code(self):
        for rows, width in ((1, 129), (17, 15), (3, 31), (0, 64)):
            value = graph(rows, width)
            policy = Schedule(matrix_engine='sve', tile=(1,16,1))
            current = lower_sve(value, policy, TARGET)
            with previous():
                original = lower_sve(value, policy, TARGET)
            self.assertEqual(VectorLLVMEmitter().emit(current), VectorLLVMEmitter().emit(original))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeRowInterleaveTests(unittest.TestCase):
    def test_order_special_values_and_fresh_inputs(self):
        import numpy as np
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'interleaved-rows')
        rng = np.random.default_rng(241024)
        for backend in ('llvm', 'c'):
            for rows, width in ((2, 32), (3, 33), (17, 65), (64, 128)):
                for kind in ('sum', 'group', 'exp'):
                    data = rng.normal(size=(rows, width)).astype('f4')
                    calls = []
                    for enabled in (False, True):
                        with nullcontext() if enabled else previous():
                            executable = compiler.build(graph(rows, width, kind), backend=backend,
                                schedule=Schedule(matrix_engine='sve', tile=(1,16,1)))
                        calls.append(executable.prepare(x=data))
                    for special in (False, True):
                        if special:
                            data.flat[:8] = [np.inf, -np.inf, np.nan, -0., 0., 1e20, -1e20, 1e-30]
                        results = [tuple(a.copy() for a in call()) for call in calls]
                        for a, b in zip(*results):
                            np.testing.assert_array_equal(a, b)
                            finite = np.isfinite(a)
                            np.testing.assert_array_equal(a.view('u4')[finite], b.view('u4')[finite])
                        if kind == 'sum':
                            expected = np.zeros(rows, 'f4')
                            with np.errstate(invalid='ignore'):
                                for col in range(width): expected = (expected + data[:, col]).astype('f4')
                            np.testing.assert_array_equal(results[1][0], expected)
