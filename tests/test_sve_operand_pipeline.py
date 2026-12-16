"""Backend isolation, static bounds and scoped source-reuse for operand staging."""

from dataclasses import replace
import unittest
from unittest.mock import patch

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.compilation_reuse import arm_program, compilation_scope
from aks.lowering import Instruction
from aks.sve_operand_pipeline import OperandPipelineLowerer, _stage, eligible
from test_auto_schedule import TARGET, offline_compiler


def graph(size, operation='dot', rank=2, order='reassociated'):
    x, y = input_tensor('x', (3 * size,)), input_tensor('y', (3 * size,))
    value = x * y if operation == 'dot' else x.abs() if operation == 'asum' else x * x
    if rank == 2:
        value = value.reshape(3, size)
    return Kernel('operand_pipeline', value.sum(axis=rank - 1, order=order))


def walk(body):
    for ins in body:
        yield ins
        yield from walk(ins.body)


class OperandPipelineTests(unittest.TestCase):
    def test_backend_graph_and_numerical_scope(self):
        compiler = offline_compiler()
        for bits in (128, 256, 512, 2048):
            target = replace(TARGET, sve_bits=bits)
            width = bits // 8
            schedule = Schedule(matrix_engine='sve', tile=(1, width, 1), math_mode='fast')
            for operation in ('dot', 'square'):
                kernel = graph(width * 19 + 3, operation)
                baseline = lower_sve(kernel, schedule, target)
                for backend, emitter in (('c', VectorCEmitter), ('llvm', VectorLLVMEmitter)):
                    actual = arm_program(compiler, kernel, backend, schedule, target)
                    self.assertEqual(eligible(kernel, backend, schedule), backend == 'c')
                    self.assertEqual(emitter().emit(actual) != emitter().emit(baseline), backend == 'c')
                    self.assertEqual(actual.workspace_bytes, baseline.workspace_bytes)
                    loops = [i for i in walk(actual.body) if i.op == 'reduce_group']
                    self.assertEqual(loops[0].attrs['extent'], 9 if backend == 'c' else 19)
            for size, operation, rank, order, math in (
                    (0, 'dot', 2, 'reassociated', 'fast'),
                    (width * 15 + 3, 'dot', 2, 'reassociated', 'fast'),
                    (width * 20, 'dot', 1, 'reassociated', 'fast'),
                    (width * 20, 'dot', 2, 'ordered', 'strict'),
                    (width * 20, 'dot', 2, 'reassociated', 'strict'),
                    (width * 20, 'asum', 2, 'reassociated', 'strict')):
                kernel = graph(size, operation, rank, order)
                selected = replace(schedule, math_mode=math)
                before = lower_sve(kernel, selected, target)
                after = arm_program(compiler, kernel, 'c', selected, target)
                self.assertEqual(VectorCEmitter().emit(before), VectorCEmitter().emit(after))

    def test_loop_legality_rejects_unknown_effects_and_bounds(self):
        kernel = graph(4099)
        schedule = Schedule(matrix_engine='sve', tile=(1, 64, 1), math_mode='fast')
        target = replace(TARGET, sve_bits=512)
        program = lower_sve(kernel, schedule, target)
        loop, = [i for i in walk(program.body) if i.op == 'reduce_group']
        lowerer = OperandPipelineLowerer(kernel, schedule, target)
        for changed in (replace(loop, op='for'),
                        replace(loop, attrs=dict(loop.attrs, extent=15)),
                        replace(loop, body=[*loop.body, Instruction('unknown_effect')]),
                        replace(loop, body=[Instruction('arm_add', body=[Instruction('constant')])])):
            counter = lowerer.counter
            self.assertIsNone(_stage(lowerer, changed))
            self.assertEqual(lowerer.counter, counter)

    def test_factored_rotation_preserves_workspace_and_odd_drain(self):
        from aks.workspace_demand import analyze
        compiler = offline_compiler()
        for bits in (128, 256, 512, 2048):
            target = replace(TARGET, sve_bits=bits)
            width = bits // 8
            schedule = Schedule(matrix_engine='sve', tile=(1, width, 1), math_mode='fast')
            for trips in (16, 17, 18, 19, 32, 33, 34):
                for operation in ('dot', 'square'):
                    kernel = graph(width * trips + 3, operation)
                    baseline = lower_sve(kernel, schedule, target)
                    actual = arm_program(compiler, kernel, 'c', schedule, target)
                    loop, = [i for i in walk(actual.body) if i.op == 'reduce_group']
                    self.assertEqual(loop.attrs['extent'], (trips - 1) // 2 if trips >= 17 else trips - 1)
                    self.assertEqual(analyze(actual), analyze(baseline))
                    self.assertEqual(actual.workspace_bytes, baseline.workspace_bytes)
                    definitions = [i.result.name for i in walk([*actual.setup, *actual.body]) if i.result is not None]
                    self.assertEqual(len(definitions), len(set(definitions)))
                    self.assertTrue(all(r[0] in definitions for r in actual.workspace_references))
                    if trips >= 17:
                        loads = [i for i in walk(loop.body) if i.op == 'arm_packed_load']
                        self.assertTrue(loads)
                        self.assertTrue(all(len(i.args) == 5 for i in loads))

    def test_unsupported_loop_modes_retain_original_validation(self):
        compiler = offline_compiler()
        kernel = graph(4099)
        target = replace(TARGET, sve_bits=512)
        for mode in ('split', 'split-full'):
            schedule = Schedule(matrix_engine='sve', tile=(1, 64, 1), math_mode='fast', vector_loop=mode)
            self.assertFalse(eligible(kernel, 'c', schedule))
            for backend in ('c', 'llvm'):
                with self.assertRaisesRegex(NotImplementedError, 'vector loop strategies'):
                    arm_program(compiler, kernel, backend, schedule, target)

    def test_compilation_cache_separates_backends_and_strict_mode(self):
        import aks.sve_operand_pipeline as pipeline
        compiler = offline_compiler()
        kernel = graph(4099)
        schedule = Schedule(matrix_engine='sve', tile=(1, 64, 1), math_mode='fast')
        target = replace(TARGET, sve_bits=512)
        with patch.object(pipeline, 'lower', wraps=pipeline.lower) as lower:
            with compilation_scope(compiler, lowering=True):
                first = arm_program(compiler, kernel, 'c', schedule, target)
                expected = VectorCEmitter().emit(first)
                first.body.clear()
                second = arm_program(compiler, kernel, 'c', schedule, target)
                self.assertEqual(VectorCEmitter().emit(second), expected)
                self.assertEqual(lower.call_count, 1)
                for backend, selected in (('llvm', schedule), ('c', replace(schedule, math_mode='strict'))):
                    arm_program(compiler, kernel, backend, selected, target)
                self.assertEqual(lower.call_count, 1)


if __name__ == '__main__':
    unittest.main()
