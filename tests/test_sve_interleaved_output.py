import os
import unittest
from dataclasses import replace

import numpy as np

from aks import Kernel, arange, input_tensor, select
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.compiler_pipeline import plan_source
from aks.vector_phases import walk
from test_auto_schedule import TARGET, offline_compiler


def channels(records, dtype='f32', *, modulus=2, phase=0, inverted=False):
    src = input_tensor('samples', (records, 2), dtype)
    a, b = src[:, 0], src[:, 1]
    index = arange(2 * records)
    residue = index % modulus
    mask = residue.ne(phase) if inverted else residue.eq(phase)
    return Kernel('combine', select(mask, (a - b).take(index // 2),
                                     (a + b).take(index // 2)).reshape(records, 2))


class InterleavedOutputTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_byte_products_across_pairs(self):
        from aks.runtime import Compiler
        from aks.target import Target
        compiler = Compiler()
        rng = np.random.default_rng(652)
        count = 51
        i = arange(count) * 2
        j = arange(2 * count)
        for dtype, storage in (('i8', 'i1'), ('u8', 'u1')):
            x, y = [input_tensor(name, (2 * count, 2), dtype) for name in ('x', 'y')]
            a, b = x[:, 0].cast('i32'), x[:, 1].cast('i32')
            c, d = y[:, 0].cast('i32'), y[:, 1].cast('i32')
            first, second = a * c - b * d, b * c + a * d
            u = first.take(i + 1) + first.take(i)
            v = second.take(i) + second.take(i + 1)
            graph = Kernel('products', select((j % 2).eq(0), u.take(j // 2),
                                              v.take(j // 2)).reshape(count, 2))
            left, right = [rng.integers(0, 256, size=x.shape).astype(storage) for _ in range(2)]
            left[:2] = np.array([128, 255], dtype='u1').view(storage)
            right[:2] = left[:2, ::-1]
            for backend in ('c', 'llvm'):
                schedule, _ = plan_source(graph, compiler, Target.host(), backend, None)
                program = lower_sve(graph, schedule, Target.host())
                self.assertIn('arm_byte_dot', {op.op for op in walk(program.body)})
                exe = compiler.build(graph, backend=backend, schedule=schedule).native(compiler)
                for l, r in ((left, right), (left[:, ::-1], right), (left, right[::-1]),
                             (np.broadcast_to(left[:1], left.shape), right)):
                    result = np.full((count + 2, 2), -999, dtype='i4')
                    exe.prepare(x=l, y=r, outputs=(result[1:-1],))()
                    expected, = graph.interpret(x=l, y=r)
                    np.testing.assert_array_equal(result[1:-1], expected)
                    np.testing.assert_array_equal(result[[0, -1]], -999)

    def test_project_neighbor_fields_with_bounded_and_irregular_indices(self):
        from aks.sve_interleaved_output import fields
        for length in (32, 35, 67):
            x, y = (input_tensor(name, (length,), 'i32') for name in ('x', 'y'))
            index = arange(length)
            even = (index // 2) * 2
            odd = select(even + 1 < length, even + 1, 0)
            left = x.take(even) - x.take(odd)
            right = y.take(odd) * y.take(even)
            mask = (index % 2).ne(0)
            graph = Kernel('neighbors', select(mask, left, right))
            pair = fields(graph.outputs[0])
            self.assertIsNotNone(pair)
            a = np.arange(length, dtype='i4')[::-1]
            b = np.arange(length, dtype='i4') + 7
            actual = Kernel('pair', pair).interpret(x=a, y=b)
            expected, = graph.interpret(x=a, y=b)
            np.testing.assert_array_equal(np.stack(actual, axis=1).ravel(), expected[:length // 2 * 2])
            for backend in ('c', 'llvm'):
                cc = offline_compiler()
                s, stages = plan_source(graph, cc, TARGET, backend, None, allow_host_queries=False)
                self.assertIsNone(stages)
                program = lower_sve(graph, s, TARGET)
                ops = {ins.op for ins in walk(program.body)}
                self.assertIn('arm_store_pair', ops)
                self.assertIn('arm_load_field', ops)
                self.assertEqual('store' in ops, bool(length % 2))
            unsafe = select(mask, x.take(index + 1), right)
            self.assertIsNone(fields(unsafe))

    def test_ordinary_plan_generates_structured_memory_ops(self):
        for width in (128, 256, 512):
            target = replace(TARGET, sve_bits=width)
            for dtype, backend in (('f32', 'llvm'), ('i32', 'c')):
                graph = channels(37, dtype)
                compiler = offline_compiler()
                schedule, stages = plan_source(graph, compiler, target, backend, None, allow_host_queries=False)
                self.assertIsNone(stages)
                program = lower_sve(graph, schedule, target)
                self.assertEqual(program.workspace_bytes, 0)
                self.assertIn('arm_load_field', {ins.op for ins in walk(program.body)})
                src = (VectorCEmitter() if backend == 'c' else VectorLLVMEmitter()).emit(program)
                self.assertIn('st2', src)
                self.assertIn('ld2', src)

    def test_irregular_selector_and_strided_destination(self):
        graph = channels(37)
        schedule, _ = plan_source(graph, offline_compiler(), TARGET, 'c', None, allow_host_queries=False)
        for g, s in ((channels(37, modulus=3), schedule),
                     (graph, replace(schedule, output_layout='strided'))):
            program = lower_sve(g, s, TARGET)
            self.assertNotIn('arm_store_pair', {ins.op for ins in walk(program.body)})

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 worker required')
    def test_rebind_field_strides_tails_and_predicate_phase(self):
        from aks.runtime import Compiler
        from aks.target import Target
        data = np.arange(74, dtype='i4').reshape(37, 2)
        compiler = Compiler()
        for backend in ('c', 'llvm'):
            for phase, inverted in ((0, False), (1, False), (1, True)):
                graph = channels(37, 'i32', phase=phase, inverted=inverted)
                schedule, _ = plan_source(graph, compiler, Target.host(), backend, None)
                exe = compiler.build(graph, backend=backend, schedule=schedule).native(compiler)
                for x in (data, data[::-1], data[:, ::-1], np.broadcast_to(data[:1], data.shape)):
                    buffer = np.full(76, -999, 'i4')
                    output = buffer[1:-1].reshape(37, 2)
                    call = exe.prepare(samples=x, outputs=(output,))
                    call()
                    left, right = x[:, 0] - x[:, 1], x[:, 0] + x[:, 1]
                    if bool(phase) != inverted:
                        left, right = right, left
                    np.testing.assert_array_equal(output, np.stack((left, right), axis=1))
                    np.testing.assert_array_equal(buffer[[0, -1]], [-999, -999])
