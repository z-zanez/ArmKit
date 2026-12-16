"""Shared output scans after a completed, buffered SME row."""
from contextlib import nullcontext
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.sme_row_outputs import compatible, output_scans, pressure_safe
from test_auto_schedule import TARGET
from test_sme_buffered_rows import case, composition
from test_sme_row import operations
from test_sme_streamed_reduction import schedule


def multiple_case(dtype='f32', shape=(17, 129, 33), kind='softmax'):
    graph, values = case(dtype, shape, kind)
    normalized, *statistics = graph.outputs
    bias = next(node for node in graph.inputs if node.attr('name') == 'bias')
    return Kernel(graph.name + '_outputs', (normalized, normalized * .5 + bias, *statistics)), values


def separate_scans():
    return patch('aks.sme_row_outputs.output_scans',
                 side_effect=lambda consumer, row: output_scans(consumer, row, enabled=False))


class RowOutputTests(unittest.TestCase):
    def test_common_consumers_remove_loads_without_workspace_growth(self):
        for dtype in ('f32', 'f16', 'i8'):
            for kind in ('softmax', 'layernorm'):
                graph, _ = multiple_case(dtype, kind=kind)
                with separate_scans():
                    old = lower_sme(graph, schedule(dtype), TARGET)
                new = lower_sme(graph, schedule(dtype), TARGET)
                before, after = [list(operations(p.body)) for p in (old, new)]
                loads = lambda items: sum(i.op in ('arm_workspace_load', 'arm_workspace_load_i32') for i in items)
                self.assertLess(loads(after), loads(before), (dtype, kind))
                self.assertEqual(new.workspace_bytes, old.workspace_bytes)
                self.assertEqual(sum(i.op == 'arm_za_read' for i in after), sum(i.op == 'arm_za_read' for i in before))
                for emitter in (ArmCEmitter, ArmLLVMEmitter):
                    emitter().emit(new)

    def test_single_outputs_preserve_sources(self):
        for shape in ((17, 129, 33), (17, 0, 3), (0, 129, 3)):
            graph, _ = case('f32', shape, extras=False)
            with separate_scans():
                old = lower_sme(graph, schedule('f32'), TARGET)
            new = lower_sme(graph, schedule('f32'), TARGET)
            for emitter in (ArmCEmitter, ArmLLVMEmitter):
                self.assertEqual(emitter().emit(old), emitter().emit(new))

    def test_do_not_cross_coordinate_or_reused_storage_boundaries(self):
        x, y = input_tensor('x', (7, 129)), input_tensor('y', (7, 129))
        consumer = SimpleNamespace(product=x, cache=SimpleNamespace(slots={}))
        self.assertTrue(compatible(consumer, ((0, x), (1, x * .5))))
        self.assertFalse(compatible(consumer, ((0, x), (1, x.sum(1)))))
        self.assertFalse(compatible(consumer, ((0, x), (1, y))))
        consumer.cache.slots = {x: [0, True], y: [0, False]}
        self.assertFalse(compatible(consumer, ((0, x), (1, x * .5))))

    def test_rejected_pressure_keeps_original_sources_and_cache_state(self):
        graph, _ = multiple_case()
        with separate_scans():
            old = lower_sme(graph, schedule('f32'), TARGET)
        with patch('aks.sme_row_outputs.pressure_safe', return_value=False):
            new = lower_sme(graph, schedule('f32'), TARGET)
        for emitter in (ArmCEmitter, ArmLLVMEmitter):
            self.assertEqual(emitter().emit(old), emitter().emit(new))

    def test_unknown_or_increased_pressure_rejects_fusion(self):
        from aks.lowering import Instruction, Value
        x, y = Value('x', 'vf32'), Value('y', 'vf32')
        old = [Instruction('load', x), Instruction('use', args=(x,))]
        new = [Instruction('load', x), Instruction('load', y), Instruction('use', args=(x, y))]
        self.assertFalse(pressure_safe(old, new, live_out=()))
        self.assertFalse(pressure_safe(old, [Instruction('while')], live_out=()))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeRowOutputTests(unittest.TestCase):
    def test_replay_tails_views_cache_and_export(self):
        from aks import ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'row-outputs'
        root.mkdir(parents=True)
        compiler = Compiler(cache_dir=root / 'cache')
        with NativePool(2, compiler=compiler, placement='single-numa') as pool:
            for backend in ('c', 'llvm'):
                for dtype in ('f32', 'f16', 'bf16', 'i8'):
                    for shape, kind in (((17, 129, 33), 'softmax'), ((33, 65, 0), 'layernorm'),
                                        ((1, 257, 17), 'layernorm'), ((0, 129, 3), 'softmax')):
                        graph, values = multiple_case(dtype, shape, kind)
                        values = {name: array[..., ::-1] for name, array in values.items()}
                        executables = []
                        for legacy in (True, False):
                            with separate_scans() if legacy else nullcontext():
                                plan = composition(graph, compiler, pool.target, backend)
                                executables.append(plan.build(compiler, pool=pool))
                        calls, guards = [], []
                        for executable in executables:
                            output_guards = [guarded_empty(node.shape, node.dtype.numpy_name) for node in graph.outputs]
                            workspace = guarded_empty((executable.workspace_bytes,), 'u1')
                            guards.extend([*output_guards, workspace])
                            calls.append(executable.prepare(**values,
                                outputs=tuple(g.array[..., ::-1] for g in output_guards),
                                workspace=workspace.array, buffer_checks='native', dispatch='native'))
                        def check():
                            with np.errstate(all='ignore'):
                                expected = graph.interpret(**values)
                            pairs = [call() for call in calls]
                            for before, after, reference in zip(*pairs, expected):
                                np.testing.assert_array_equal(before, after)
                                np.testing.assert_allclose(after, reference, rtol=4e-4, atol=4e-4, equal_nan=True)
                            for guard in guards:
                                guard.check()
                        check()
                        values['a'][...] = -values['a']
                        check()
                        if shape == (17, 129, 33):
                            values['bias'][::31] = np.nan
                            check()
                            bindings = dict(values, **{'out'+str(i): v for i, v in enumerate(calls[1].outputs)})
                            directory = root / (backend + '-' + dtype + '-export')
                            export_program(calls[1].graph, directory, bindings=bindings)
                            for output in calls[1].outputs:
                                output.fill(123)
                            with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('reload compiled')):
                                with ProgramBundle(directory).prepare(bindings, pool=pool) as loaded:
                                    loaded()
                            with np.errstate(all='ignore'):
                                expected = graph.interpret(**values)
                            for actual, reference in zip(calls[1].outputs, expected):
                                np.testing.assert_allclose(actual, reference, rtol=4e-4, atol=4e-4, equal_nan=True)
                            for guard in guards:
                                guard.check()


if __name__ == '__main__':
    unittest.main()
