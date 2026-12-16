"""BF16 boundary simplification keeps masks, SSA users and special-value bits."""
from contextlib import contextmanager
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Buffer, arange, store
from aks.lowering import Instruction, Value
from aks.half_conversion import simplify_bfloat_rounding


def packed_operand(lowerer, node, indices, axis, predicate, body):
    return lowerer.vector_expression(node, indices, axis, predicate, body, {})


@contextmanager
def previous():
    from aks.sve_half_memory import store_bits
    def packed_store(*args, **kwargs):
        with patch('aks.sve_reference.vector_operand', side_effect=packed_operand):
            return store_bits(*args, **kwargs)
    with patch('aks.half_conversion.simplify_bfloat_rounding',
               side_effect=lambda body, setup=(): (body, setup)), \
            patch('aks.sve_half_memory.store_bits', side_effect=packed_store):
        yield


def convert(x, out: Buffer):
    store(out, arange(x.shape[0]), x.cast('bf16'))


def arithmetic(x, out: Buffer):
    store(out, arange(x.shape[0]), x * .125 + .5)


def masked_convert(buffer, origin, values, mask, stride):
    return store(buffer, origin + arange(values.shape[-1]) * stride,
                 values.cast('bf16'), mask=mask)


def chain(x, b, c, count, precision):
    value = x
    for i in range(count):
        p = value.cast(precision) @ b
        total = p.sum(1, keepdims=True)
        value = (p * .03125).cast(precision) @ c + total * .001
    return value


class HalfConversionTests(unittest.TestCase):
    def test_real_store_eliminates_redundant_rounding(self):
        from aks import Schedule, input_tensor, kernel
        from aks.arm import lower_sve
        from aks.source_memory import buffer_input
        from aks.atomic_memory import _walk
        from test_auto_schedule import TARGET
        graph = kernel(arithmetic).trace(input_tensor('x', (17,), 'bf16'), buffer_input('out', (17,), 'bf16'))
        schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1))
        with patch('aks.half_conversion.simplify_bfloat_rounding',
                   side_effect=lambda body, setup=(): (body, setup)):
            old = lower_sve(graph, schedule, TARGET)
        new = lower_sve(graph, schedule, TARGET)
        count = lambda p: sum(i.op == 'arm_bfloat_round' for i in _walk(p.body))
        self.assertGreater(count(old), count(new))

    def test_aliases_and_multiple_users(self):
        p, x, a, b, c = [Value(name, 'vf32') for name in 'pxabc']
        body = [Instruction('arm_bfloat_round', a, (p, x)),
                Instruction('arm_bfloat_round', b, (p, a)),
                Instruction('arm_bfloat_round', c, (p, b)),
                Instruction('use', args=(a, b, c), attrs={'nested': [(c,)]})]
        result, _ = simplify_bfloat_rounding(body)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[-1].args, (a, a, a))
        self.assertEqual(result[-1].attrs, {'nested': [(a,)]})
        self.assertEqual(body[-1].args, (a, b, c))

    def test_masks_scopes_and_fp16_are_preserved(self):
        p, q, x, a, b = [Value(name, 'vf32') for name in 'pqxab']
        for op, second_predicate, nested in (
                ('arm_half_round', p, False),
                ('arm_bfloat_round', q, False),
                ('arm_bfloat_round', p, True)):
            first = Instruction(op, a, (p, x))
            second = Instruction(op, b, (second_predicate, a))
            body = [first, Instruction('scope', body=[second])] if nested else [first, second]
            self.assertEqual(simplify_bfloat_rounding(body)[0], body)

    def test_nested_result_references(self):
        p, x, a, b = [Value(name, 'vf32') for name in 'pxab']
        body = [Instruction('reduce', args=(b,), body=[
            Instruction('arm_bfloat_round', a, (p, x)),
            Instruction('arm_bfloat_round', b, (p, a))])]
        result, _ = simplify_bfloat_rounding(body)
        self.assertEqual(result[0].args, (a,))
        self.assertEqual(len(result[0].body), 1)

    def test_branch_and_while_boundaries_follow_removed_instructions(self):
        p, x, a, b, c = [Value(name, 'vf32') for name in 'pxabc']
        for key in ('then_count', 'condition_count'):
            body = [Instruction('region', attrs={key: 2}, body=[
                Instruction('arm_bfloat_round', a, (p,x)),
                Instruction('arm_bfloat_round', b, (p,a)),
                Instruction('arm_bfloat_round', c, (p,x))])]
            result, _ = simplify_bfloat_rounding(body)
            self.assertEqual(result[0].attrs[key], 1)
            self.assertEqual([ins.result for ins in result[0].body], [a,c])


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires LX2')
class NativeHalfConversionTests(unittest.TestCase):
    def test_arithmetic_all_half_encodings(self):
        from aks import bfloat16_dtype, jit
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'half-arithmetic')
        for backend in ('llvm', 'c'):
            for dtype in (np.float16, bfloat16_dtype()):
                data = np.arange(65536, dtype='u2').view(dtype)
                outputs = [np.empty_like(data) for _ in range(2)]
                with jit(arithmetic, compiler=compiler, backend=backend) as baseline, \
                        jit(arithmetic, compiler=compiler, backend=backend) as candidate:
                    with previous():
                        baseline.compile(data, outputs[0])
                    candidate.compile(data, outputs[1])
                    with baseline.prepare(data, outputs[0]) as a, candidate.prepare(data, outputs[1]) as b:
                        a()
                        b()
                        np.testing.assert_array_equal(outputs[0].view('u2'), outputs[1].view('u2'))

    def test_all_bf16_patterns_and_rounding_boundaries(self):
        from aks import bfloat16_dtype, jit
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'conversion')
        high = np.arange(65536, dtype='u4') << 16
        # Every BF16 value, ties on both sides, and signaling/quiet NaN payloads.
        bits = np.concatenate([high | low for low in (0, 1, 0x7fff, 0x8000, 0x8001, 0xffff)])
        for backend in ('llvm', 'c'):
            for size in (17, bits.size):
                data = bits[:size].view('f4').copy()
                outputs = [np.empty(size, dtype=bfloat16_dtype()) for _ in range(2)]
                with jit(convert, compiler=compiler, backend=backend) as baseline, \
                        jit(convert, compiler=compiler, backend=backend) as candidate:
                    with previous():
                        before = baseline.compile(data, outputs[0])
                    after = candidate.compile(data, outputs[1])
                    with baseline.prepare(data, outputs[0]) as a, candidate.prepare(data, outputs[1]) as b:
                        for _ in range(2):
                            data.view('u4')[:] = np.roll(data.view('u4'), 1)
                            a()
                            b()
                            expected, actual = outputs
                            np.testing.assert_array_equal(actual.view('u2'), expected.view('u2'))
                            raw = data.view('u4')
                            nan = (raw & 0x7fffffff) > 0x7f800000
                            wanted = np.where(nan, raw | 0x00400000,
                                              raw + 0x7fff + ((raw >> 16) & 1)) >> 16
                            np.testing.assert_array_equal(actual.view('u2'), wanted.astype('u2'))

    def test_masked_strided_stores_and_prefix_failures(self):
        from aks import bfloat16_dtype, input_tensor, kernel
        from aks.source_memory import buffer_input
        from test_sve_reference_half import NativeHalfExecution
        dtype = bfloat16_dtype()
        values = np.resize(np.array([0, 1, 0x80000000, 0x3f808000, 0x7f800001,
                                     0x7fc12345, 0xff800000, 0x00800001], 'u4'), 37).view('f4')
        for self.backend in ('llvm', 'c'):
            for stride, origin, transpose in ((1,0,False), (2,3,True), (-2,90,False),
                                               (1,-3,False), (2,127,False)):
                buffer = buffer_input('buffer', (3,44), 'bf16')
                graph = kernel(masked_convert).trace(buffer.T if transpose else buffer,
                    input_tensor('origin', (), 'i32'), input_tensor('values', (37,)),
                    input_tensor('mask', (37,), 'bool'), stride)
                for all_active in (False, True):
                    data = dict(buffer=np.zeros((3,44), dtype), origin=np.array(origin, 'i4'),
                                values=values, mask=np.ones(37,bool) if all_active else np.arange(37)%3 != 0)
                    NativeHalfExecution.compare(self, graph, data)


if __name__ == '__main__':
    unittest.main()
