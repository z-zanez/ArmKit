import os
from pathlib import Path
import unittest

from aks import BlockPolicy, Kernel, for_loop, input_tensor
from aks.block_planner import plan
from test_auto_schedule import TARGET
from test_compact_epilogue import schedule


def graph(dtype, rows, depth, columns):
    initial = input_tensor('initial', (rows, columns), 'f32')
    left = input_tensor('left', (rows, depth), dtype)
    right = input_tensor('right', (depth, columns), dtype)
    count = input_tensor('count', (), 'i32')
    return Kernel('short_half_pipeline', for_loop(count, initial,
        lambda index, state, first, second: state + first @ second,
        captures=(left, right)))


class ShortHalfPipelineTests(unittest.TestCase):
    def test_automatic_depth_uses_reduction_groups(self):
        for dtype in ('f16', 'bf16'):
            for depth in (15, 31, 32, 33, 64, 65, 96, 127):
                selected = plan(graph(dtype, 33, depth, 48), schedule(dtype), TARGET)
                choices = [choice for region in selected.regions for choice in region.matrices]
                self.assertTrue(choices)
                for choice in choices:
                    self.assertEqual(choice.pipeline_depth > 1, depth >= 32)
                    self.assertLessEqual(choice.operand_vectors, 20)
                disabled = plan(graph(dtype, 33, depth, 48), schedule(dtype), TARGET,
                                BlockPolicy(pipeline=1))
                self.assertTrue(all(choice.pipeline_depth == 1
                    for region in disabled.regions for choice in region.matrices))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class NativeShortHalfPipelineTests(unittest.TestCase):
    def test_both_backends_preserve_order_and_guards(self):
        import numpy as np
        from dataclasses import replace
        from aks import Target, bfloat16_dtype
        from aks.auto_schedule import _default_schedule
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty

        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'short-half'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(261116)
        for backend in ('c', 'llvm'):
            for dtype in ('f16', 'bf16'):
                storage = 'f2' if dtype == 'f16' else bfloat16_dtype()
                for rows, depth, columns in ((17, 31, 33), (33, 32, 48), (32, 64, 32), (19, 65, 47)):
                    kernel = graph(dtype, rows, depth, columns)
                    selected = _default_schedule(kernel, compiler=compiler, target=Target.host(), backend=backend)
                    arrays = dict(initial=guarded_copy(rng.normal(0, .1, (rows, columns)).astype('f4')),
                        left=guarded_copy(rng.normal(0, .1, (rows, depth)).astype(storage)[:, ::-1]),
                        right=guarded_copy(rng.normal(0, .1, (depth, columns)).astype(storage)),
                        count=guarded_copy(np.array(0, 'i4')))
                    values = {name: item.array for name, item in arrays.items()}
                    outputs, calls, guards = [], [], []
                    for config in (replace(selected, _block_policy=BlockPolicy(pipeline=1)), selected):
                        executable = compiler.build(kernel, backend=backend, schedule=config)
                        output = guarded_empty((rows, columns), 'f4')
                        scratch = guarded_empty((executable.workspace_bytes,), 'u1')
                        calls.append(executable.prepare(**values, outputs=(output.array,), workspace=scratch.array))
                        outputs.append(output.array)
                        guards.extend((output, scratch))
                    for iterations in (0, 1, 3):
                        values['count'][...] = iterations
                        values['left'][...] = (-values['left'].astype('f4')).astype(storage)
                        for call in calls:
                            call()
                        np.testing.assert_array_equal(outputs[0].view('u4'), outputs[1].view('u4'))
                        for item in (*arrays.values(), *guards):
                            item.check()
