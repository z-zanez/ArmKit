"""Invariant batch layouts survive loop iterations, replay and exports."""
from contextlib import nullcontext
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, OperatorBundle, bfloat16_dtype, export_bundle, for_loop, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmLLVMEmitter
from aks.region_operands import invariant_snapshot_views
from aks.runtime import Compiler
from aks.testing import guarded_copy, guarded_empty
from test_auto_schedule import TARGET
from test_region_sme import walk


def unbatched_invariants(nodes, leaders, moving, materialized):
    selected = invariant_snapshot_views(nodes, leaders, moving, materialized)
    operands = {a for n in nodes if n.op == 'matmul' for a in n.args}
    return selected & operands


def graph_for(shape, dtype, varying=False, nested=False):
    a = input_tensor('a', shape, dtype)
    b = input_tensor('b', (shape[-1], 19), dtype)
    result = 'i32' if dtype == 'i8' else 'f32'
    state = input_tensor('state', (*shape[:-1], 19), result)
    count = input_tensor('count', (), 'i32')

    def half(value):
        scaled = value * .5
        return scaled.cast(dtype, rounding='trunc', saturate=True) if dtype == 'i8' else scaled.cast(dtype)

    def update(i, state, left, right):
        return state + left @ right

    if nested:
        def outer(i, state, left, right, end):
            value = for_loop(end, state, update, captures=(left, right))
            return value, half(left)
        output = for_loop(count, (state, a), outer, captures=(b, count))[0]
    elif varying:
        output = for_loop(count, (state, a), lambda i, s, x, w:
                          (s + x @ w, half(x)), captures=(b,))[0]
    else:
        output = for_loop(count, state, update, captures=(a, b))
    return Kernel('persistent_batch', output)


def schedule(dtype):
    return Schedule(matrix_engine='sme', tile=(16, 32, 32), workspace_reuse=True,
                    state_rotation=True, bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')


class BatchedLoopPackingTests(unittest.TestCase):
    def test_selection_budget_and_fallback(self):
        from llvmlite import binding
        for dtype in ('bf16', 'f16', 'i8'):
            for shape, allowed in (((4, 16, 33), True), ((4, 32, 64), True),
                                   ((3, 17, 33), False), ((64, 16, 128), False)):
                for varying in (False, True):
                    program = lower_sme(graph_for(shape, dtype, varying), schedule(dtype), TARGET)
                    selected = any(i.attrs.get('invariant_batch_packing') for i in walk(program.body))
                    self.assertEqual(selected, allowed and not varying, (dtype, shape, varying))
                    binding.parse_assembly(ArmLLVMEmitter().emit(program)).verify()

    @unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
    def test_native_replay_exports_and_nested_reset(self):
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'batched-loop-packing'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(25471)
        cases = [(shape, dtype, varying, False) for dtype in ('bf16', 'f16', 'i8')
                 for shape in ((4, 16, 33), (4, 32, 64), (3, 17, 33)) for varying in (False, True)]
        cases.append(((4, 32, 64), 'bf16', False, True))
        for backend in ('llvm', 'c'):
            for case, (shape, dtype, varying, nested) in enumerate(cases):
                graph = graph_for(shape, dtype, varying, nested)
                storage = {'bf16': bfloat16_dtype(), 'f16': 'f2', 'i8': 'i1'}[dtype]
                result = 'i4' if dtype == 'i8' else 'f4'
                arrays = dict(a=guarded_copy(np.zeros(shape, storage)),
                              b=guarded_copy(np.zeros((shape[-1], 19), storage)),
                              state=guarded_copy(np.zeros((*shape[:-1], 19), result)),
                              count=guarded_copy(np.array(0, 'i4')))
                outputs, workspaces, calls = [], [], []
                for active in (False, True):
                    with nullcontext() if active else patch(
                            'aks.region_operands.invariant_snapshot_views', unbatched_invariants):
                        executable = compiler.build(graph, backend=backend, schedule=schedule(dtype))
                    if active:
                        directory = root / f'{backend}-{case}-export'
                        export_bundle(executable, directory)
                        executable = OperatorBundle(directory).load()
                    out = guarded_empty((*shape[:-1], 19), result)
                    work = guarded_empty((executable.workspace_bytes,), 'u1')
                    calls.append(executable.prepare(**{k: v.array for k, v in arrays.items()},
                                                    outputs=(out.array,), workspace=work.array))
                    outputs.append(out)
                    workspaces.append(work)
                for steps in (-1, 0, 1, 3):
                    arrays['count'].array[...] = steps
                    for name in ('a', 'b', 'state'):
                        value = arrays[name].array
                        value[:] = rng.integers(-4, 5, value.shape) if dtype == 'i8' else rng.normal(0, .15, value.shape)
                    for call in calls:
                        call()
                    np.testing.assert_array_equal(outputs[0].array, outputs[1].array)
                    a, b = (arrays[name].array.copy() for name in ('a', 'b'))
                    expected = arrays['state'].array.astype('f8')
                    for _ in range(max(steps, 0)):
                        for _ in range(max(steps, 0) if nested else 1):
                            expected = (expected + a.astype('f8') @ b.astype('f8')).astype(result).astype('f8')
                        if varying or nested:
                            a = (a.astype('f4') * .5).astype(storage)
                    np.testing.assert_allclose(outputs[1].array, expected, rtol=3e-5, atol=3e-6)
                    for guard in (*arrays.values(), *outputs, *workspaces):
                        guard.check()


if __name__ == '__main__':
    unittest.main()
