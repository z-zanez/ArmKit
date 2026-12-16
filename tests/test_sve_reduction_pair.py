"""Scope, recurrence structure, workspace references and cached source isolation."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.compilation_reuse import arm_program, clone_program, compilation_scope
from aks.lowering import Instruction
from aks.sve_reduction_pair import eligible, instructions, pair_iterations
from aks.workspace_demand import analyze
from test_auto_schedule import TARGET, offline_compiler


def graph(size, operation='dot', rows=None, order='reassociated'):
    count = size if rows is None else rows*size
    x, y = input_tensor('x', (count,)), input_tensor('y', (count,))
    value = x*y if operation == 'dot' else x.abs() if operation == 'asum' else x*x
    if rows is not None:
        value = value.reshape(rows, size)
    return Kernel('serial_pair', value.sum(axis=0 if rows is None else 1, order=order))


class SerialReductionPairTests(unittest.TestCase):
    def test_vector_widths_and_odd_drain(self):
        compiler = offline_compiler()
        for bits in (128, 256, 512, 2048):
            target = replace(TARGET, sve_bits=bits)
            width = bits//8
            for op in ('dot', 'asum', 'square'):
                schedule = Schedule(matrix_engine='sve', tile=(1, width, 1),
                                    math_mode='strict' if op == 'asum' else 'fast')
                for trips in (16, 17, 32, 33):
                    kernel = graph(trips*width+3, op)
                    before = lower_sve(kernel, schedule, target)
                    after = arm_program(compiler, kernel, 'llvm', schedule, target)
                    self.assertNotEqual(VectorLLVMEmitter().emit(before), VectorLLVMEmitter().emit(after))
                    loops = [i for i in instructions(after.body) if i.op == 'reduce_group']
                    self.assertEqual(len(loops), 1)
                    self.assertEqual(loops[0].attrs['extent'], trips//2)
                    self.assertEqual(len(loops[0].attrs['accs']), 4)
                    self.assertEqual(analyze(before), analyze(after))
                    self.assertEqual(before.workspace_bytes, after.workspace_bytes)
                    defs = [i.result.name for i in instructions([*after.setup, *after.body]) if i.result is not None]
                    self.assertEqual(len(defs), len(set(defs)))
                    self.assertTrue(all(r[0] in defs for r in after.workspace_references))
                    self.assertEqual(len(after.workspace_references), len({r[0] for r in after.workspace_references}))

    def test_backend_rank_length_and_order_controls(self):
        compiler = offline_compiler()
        schedule = Schedule(matrix_engine='sve', tile=(1, 64, 1))
        for size, rows, order, backend in ((0, None, 'reassociated', 'llvm'),
                (963, None, 'reassociated', 'llvm'), (2049, 3, 'reassociated', 'llvm'),
                (2049, None, 'ordered', 'llvm'), (2049, None, 'reassociated', 'c')):
            kernel = graph(size, rows=rows, order=order)
            before = lower_sve(kernel, schedule, TARGET)
            after = arm_program(compiler, kernel, backend, schedule, TARGET)
            emitter = VectorLLVMEmitter if backend == 'llvm' else VectorCEmitter
            self.assertEqual(emitter().emit(before), emitter().emit(after))
        kernel = graph(2049)
        for mode in ('split', 'split-full'):
            selected = replace(schedule, vector_loop=mode)
            self.assertFalse(eligible(kernel, 'llvm', selected))
            with self.assertRaisesRegex(NotImplementedError, 'vector loop strategies'):
                arm_program(compiler, kernel, 'llvm', selected, TARGET)

    def test_illegal_bodies_and_bounds_are_unchanged(self):
        program = lower_sve(graph(2049), Schedule(matrix_engine='sve', tile=(1, 64, 1)), TARGET)
        original, = [i for i in instructions(program.body) if i.op == 'reduce_group']
        for change in ('short', 'unknown', 'nested', 'duplicate', 'registers'):
            candidate = clone_program(program)
            loop, = [i for i in instructions(candidate.body) if i.op == 'reduce_group']
            if change == 'short':
                loop.attrs['extent'] = 15
            elif change == 'unknown':
                loop.body.append(Instruction('unknown_effect'))
            elif change == 'nested':
                loop.body.append(Instruction('constant', body=[Instruction('constant')]))
            elif change == 'duplicate':
                loop.args = (loop.args[0],)*len(loop.args)
            else:
                loop.attrs['accs'] = (*loop.attrs['accs'], loop.attrs['accs'][0])
            before = clone_program(candidate)
            self.assertEqual(pair_iterations(candidate), before)
        self.assertEqual(original.attrs['extent'], 32)

    def test_cache_clones_transformed_program(self):
        import aks.sve_reduction_pair as pairing
        compiler = offline_compiler()
        kernel = graph(2049)
        schedule = Schedule(matrix_engine='sve', tile=(1, 64, 1))
        with patch.object(pairing, 'lower', wraps=pairing.lower) as lower:
            with compilation_scope(compiler, lowering=True):
                first = arm_program(compiler, kernel, 'llvm', schedule, TARGET)
                expected = VectorLLVMEmitter().emit(first)
                first.body.clear()
                second = arm_program(compiler, kernel, 'llvm', schedule, TARGET)
                self.assertEqual(VectorLLVMEmitter().emit(second), expected)
                self.assertEqual(lower.call_count, 1)
                arm_program(compiler, kernel, 'c', schedule, TARGET)
                arm_program(compiler, graph(2049, order='ordered'), 'llvm', schedule, TARGET)
                self.assertEqual(lower.call_count, 1)

    def test_carried_vector_bounds_are_explicit_and_validated(self):
        program = lower_sve(graph(2049), Schedule(matrix_engine='sve', tile=(1, 64, 1)), TARGET)
        for bounds in ((0, 4), (1, 13), (5, 4), (True, 4), (1, 4.0)):
            with self.assertRaisesRegex(ValueError, 'carried-vector bounds'):
                pair_iterations(program, carried_bounds=bounds)
        self.assertEqual(pair_iterations(program, carried_bounds=(5, 12)), program)


if __name__ == '__main__':
    unittest.main()
