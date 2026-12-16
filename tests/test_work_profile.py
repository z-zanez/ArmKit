from collections import Counter
from dataclasses import replace
import operator
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, block_scaled_matmul, input_tensor
from aks.arm import lower_sme
from aks.lowering import Value
from aks.runtime import Compiler
from aks.work_profile import _compute_work, _loads
from test_execution_profile import LX2


def count_lowered(body):
    """Interpret only scalar loop/control expressions; never execute tensor math."""
    env, counts = {}, Counter()
    binary = dict(add=operator.add, sub=operator.sub, mul=operator.mul,
                  idiv=operator.floordiv, rem=operator.mod, lt=operator.lt,
                  gt=operator.gt, eq=operator.eq)
    get = lambda v: env[v] if isinstance(v, Value) else v
    def walk(instructions):
        for inst in instructions:
            if inst.op == 'for':
                for i in range(get(inst.attrs['extent'])):
                    env[inst.attrs['iv']] = i
                    walk(inst.body)
            elif inst.op == 'if':
                if get(inst.args[0]): walk(inst.body)
            elif inst.op == 'constant': env[inst.result] = inst.attrs['value']
            elif inst.op in binary and all(a in env for a in inst.args):
                env[inst.result] = binary[inst.op](*(get(a) for a in inst.args))
            elif inst.op == 'select' and all(a in env for a in inst.args):
                env[inst.result] = get(inst.args[1] if get(inst.args[0]) else inst.args[2])
            else:
                counts[inst.op] += 1
    walk(body)
    return counts


class WorkProfileTests(unittest.TestCase):
    def test_runtime_column_exports_do_not_claim_static_row_counts(self):
        kernel = self.kernel()
        ordinary = _compute_work(kernel, Schedule(matrix_engine='sme'), LX2)
        strided = _compute_work(kernel, Schedule(matrix_engine='sme', output_layout='strided'), LX2)
        for key in ('za_row_exports', 'output_vector_stores'):
            self.assertIsNone(strided[key])
            self.assertGreater(ordinary[key], 0)
        for key in ('sme_outer_products', 'za_zeroes', 'partial_sum_bytes'):
            self.assertEqual(strided[key], ordinary[key])
        fused = Kernel('fused_work', kernel.outputs[0] + 1)
        self.assertIsNone(_compute_work(fused, Schedule(matrix_engine='sme', output_layout='strided'), LX2)['za_row_exports'])

    def setUp(self):
        self.compiler = Compiler.__new__(Compiler)
        self.compiler.identity = {'triple': 'aarch64-linux-gnu', 'version': 'BiSheng LLVM 17.0.6'}

    def kernel(self, dtype='f32', shape=(19, 35, 7), block=None):
        m, n, k = shape
        a, b = input_tensor('a', (m, k), dtype), input_tensor('b', (k, n), dtype)
        if block:
            bm, bn, bk = block
            sa = input_tensor('sa', ((m + bm - 1) // bm, (k + bk - 1) // bk))
            sb = input_tensor('sb', ((k + bk - 1) // bk, (n + bn - 1) // bn))
            return Kernel('work', block_scaled_matmul(a, b, sa, sb, block=block))
        return Kernel('work', a @ b)

    def test_sme_counts_match_independent_lowered_loop_interpreter(self):
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            for shape in ((0, 35, 7), (19, 0, 7), (19, 35, 0), (19, 35, 7), (3, 2, 1), (16, 64, 9)):
                for order in ('row-major', 'column-major'):
                    with self.subTest(dtype=dtype, shape=shape, order=order):
                        kernel = self.kernel(dtype, shape)
                        schedule = Schedule(matrix_engine='sme', tile=(16, 32, 32), tile_order=order,
                                            bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                        program = lower_sme(kernel, schedule, LX2)
                        counts = count_lowered(program.body)
                        expected = _compute_work(kernel, schedule, LX2)
                        self.assertEqual(expected['sme_outer_products'], sum(counts[op] for op in
                            ('arm_mopa', 'arm_mopa_i8', 'arm_mopa_f16', 'arm_mopa_bf16')))
                        self.assertEqual(expected['za_row_exports'], counts['arm_za_read'] + counts['arm_za_read_i32'])
                        self.assertEqual(expected['za_zeroes'], counts['arm_za_zero'])
                        self.assertEqual(expected['output_vector_stores'], counts['arm_store'] + counts['arm_store_i32'])
                        self.assertEqual(expected['partial_sum_bytes'], 0)

    def test_scale_padding_pairing_and_empty_reduction_counts(self):
        for k in (0, 1, 7, 11, 33):
            for block_k in (3, 8, 16):
                for paired in (False, True):
                    with self.subTest(k=k, block=block_k, paired=paired):
                        kernel = self.kernel('i8', (19, 35, k), block=(8, 8, block_k))
                        schedule = Schedule(matrix_engine='sme', pair_scale_groups=paired)
                        counts = count_lowered(lower_sme(kernel, schedule, LX2).body)
                        work = _compute_work(kernel, schedule, LX2)
                        self.assertEqual(work['sme_outer_products'], counts['arm_mopa_i8'])
                        self.assertEqual(work['za_row_exports'], counts['arm_za_read_i32'])
                        self.assertEqual(work['za_zeroes'], counts['arm_za_zero'])
                        self.assertEqual(work['output_vector_stores'], counts['arm_store'])
                        groups = (k + block_k - 1) // block_k
                        updates = (groups + 1) // 2 if paired else groups
                        self.assertEqual(work['partial_sum_bytes'], 19 * 35 * 4 * (2 + 2 * updates))

    def test_other_vector_lengths_and_za_tile_counts(self):
        kernel = self.kernel('i8', (19, 35, 7))
        for bits in (128, 256, 1024):
            target = replace(LX2, sve_bits=bits, sme_bits=bits)
            lanes = bits // 32
            for tiles in (1, 2, 4):
                schedule = Schedule(matrix_engine='sme', tile=(lanes, lanes * tiles, 32))
                work = _compute_work(kernel, schedule, target)
                counts = count_lowered(lower_sme(kernel, schedule, target).body)
                self.assertEqual(work['sme_outer_products'], counts['arm_mopa_i8'])
                self.assertEqual(work['za_zeroes'], counts['arm_za_zero'])
                self.assertEqual(work['za_row_exports'], counts['arm_za_read_i32'])

    def test_static_contiguous_assignment_is_not_ideal_average(self):
        kernel = self.kernel(shape=(65, 35, 7))
        schedule = Schedule(matrix_engine='sme', threads=2, task_rows=16, task_policy='static')
        work = self.compiler.inspect_gemm_work(kernel, schedule=schedule, target=LX2, include_sources=False)
        group = work['groups'][0]
        self.assertEqual([w['task_indices'] for w in group['load']['workers']], [[0, 1, 2], [3, 4]])
        self.assertEqual([t['matrix_shape'][0] for t in group['tasks']], [16, 16, 16, 16, 1])
        self.assertEqual(group['load']['upper_bound']['logical_operations'], 2 * 48 * 35 * 7)
        self.assertGreater(group['load']['upper_bound']['logical_operations'],
                           work['execution']['ideal_matrix_operations_per_worker'])

    def test_dynamic_bounds_and_caller_are_explicit(self):
        kernel = self.kernel(shape=(65, 35, 7))
        base = Schedule(matrix_engine='sme', threads=2, task_rows=16)
        dynamic = self.compiler.inspect_gemm_work(kernel, schedule=base, target=LX2)
        load = dynamic['groups'][0]['load']
        self.assertEqual(load['assignment'], 'runtime-dynamic')
        self.assertIsNone(load['workers'])
        self.assertLess(load['lower_bound']['logical_operations'], load['upper_bound']['logical_operations'])
        caller = self.compiler.inspect_gemm_work(kernel, schedule=replace(base, task_policy='caller'), target=LX2)
        self.assertEqual(caller['groups'][0]['load']['workers'][0]['task_indices'], list(range(5)))

    def test_shared_producers_and_consumer_stages_and_old_profile(self):
        kernel = self.kernel('i8', (33, 35, 7), block=(8, 8, 3))
        schedule = Schedule(matrix_engine='sme', threads=4, task_shape=(16, 16),
                            task_policy='static', shared_packing=True)
        for backend in ('c', 'llvm'):
            original = self.compiler.inspect_gemm_execution(kernel, schedule=schedule, target=LX2, backend=backend)
            work = self.compiler.inspect_gemm_work(kernel, schedule=schedule, target=LX2, backend=backend)
            self.assertEqual(work['execution'], original)
            prepare, compute = work['groups']
            self.assertEqual(prepare['totals']['sme_outer_products'], 0)
            self.assertGreater(prepare['totals']['preparation_capacity_bytes'], 0)
            self.assertEqual(compute['totals']['logical_operations'], 2 * 33 * 35 * 7)
            self.assertGreater(compute['totals']['sme_outer_products'], 0)
            self.assertFalse(work['machine_instruction_counts'])
            self.assertFalse(work['physical_memory_traffic'])

    def test_lowering_only_still_blocks_source_and_processes(self):
        for shared in (False, True):
            with (patch.object(self.compiler, '_source', side_effect=AssertionError('source')),
                  patch('aks.shared_launch.stage_source', side_effect=AssertionError('shared source')),
                  patch('subprocess.run', side_effect=AssertionError('process'))):
                work = self.compiler.inspect_gemm_work(self.kernel(), target=LX2, include_sources=False,
                    schedule=Schedule(matrix_engine='sme', threads=2, task_rows=16, shared_packing=shared))
                self.assertEqual(work['execution']['source_identity'], 'omitted')

    def test_sve_does_not_claim_sme_work_and_empty_stages_have_zero_bounds(self):
        work = self.compiler.inspect_gemm_work(self.kernel(), target=LX2,
            schedule=Schedule(matrix_engine='sve', tile=(4, 64, 1)))
        self.assertIsNone(work['groups'][0]['totals']['sme_outer_products'])
        self.assertIsNone(work['groups'][0]['load']['upper_bound']['sme_outer_products'])
        empty = _loads([], 4, 'static')
        self.assertEqual(empty['upper_bound']['task_count'], 0)
        self.assertEqual([row['task_indices'] for row in empty['workers']], [[], [], [], []])


if __name__ == '__main__': unittest.main()
