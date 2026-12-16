import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from aks import Kernel, Schedule, arange, input_tensor, select
from aks.ir import as_tensor
from aks.loop_condition_tiles import integral_states, predicate_condition
from aks.sve_predicate_reduce import horizontal


class PredicateProofTests(unittest.TestCase):
    def test_predicate_accumulators_across_vector_lengths(self):
        from llvmlite import binding
        from aks import Target
        from aks.arm import lower_sve
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
        from test_sve_axis_reduction import instructions
        for bits in (128, 384, 512):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            schedule = Schedule(matrix_engine='sve', tile=(1, bits//16, 1))
            x = input_tensor('x', (3, bits//32*2+1))
            for dtype in ('f32', 'i32'):
                value = (x>=0).cast(dtype)
                kernel = Kernel('predicate_group', (value.max(1), value.min(1, True)))
                program = lower_sve(kernel, schedule, target)
                lowered = list(instructions(program.body))
                self.assertTrue(any(i.op == 'arm_any' for i in lowered))
                self.assertFalse(any(i.op.startswith('arm_horizontal_') for i in lowered))
                self.assertTrue(any(i.op == 'reduce_group' and
                                    all(a.dtype == 'vpred' for a in i.attrs['accs']) for i in lowered))
                VectorCEmitter().emit(program)
                binding.parse_assembly(VectorLLVMEmitter().emit(program)).verify()

    def test_binary_domain_and_condition_rewrite(self):
        state = input_tensor('state_0', (33,))
        one = arange(33).cast('f32')*0+1
        cond = Kernel('condition', state.max()>0)
        for update, accepted in (((state>0).cast('f32'), True),
                                 (select(state>0, state, 0), True),
                                 (state*state, True), (state+1, False),
                                 (state*2, False)):
            body = Kernel('body', (update,))
            self.assertEqual(bool(integral_states(body, (one,), 1)), accepted)
            changed = predicate_condition(cond, body, (one,))
            self.assertEqual(changed is not cond, accepted)
            if accepted:
                reduction = next(n for n in changed.nodes if n.op == 'max')
                self.assertEqual(reduction.args[0].op, 'cast')
                for value in (0., 1.):
                    inputs = dict(state_0=np.full((33,), value, 'f4'))
                    np.testing.assert_array_equal(cond.interpret(**inputs), changed.interpret(**inputs))
        for value in (-0., -1., 2.):
            body = Kernel('body', ((state>0).cast('f32'),))
            self.assertIs(predicate_condition(cond, body, (as_tensor(value, 'f32').broadcast_to(33),)), cond)

    def test_unknown_float_and_empty_reductions_retain_old_path(self):
        for shape in ((0,), (17,)):
            x = input_tensor('x', shape)
            self.assertIsNone(horizontal(None, (x.max(),)))
            if not shape[0]:
                self.assertIsNone(horizontal(None, ((x>0).cast('f32').max(),)))
        x = input_tensor('x', (17,))
        self.assertIsNone(horizontal(None, ((x>0).cast('i32').sum(),)))
        snapshot = (x>0).cast('i32')
        self.assertIsNone(horizontal(SimpleNamespace(materialized={snapshot: (0,)}), (snapshot.max(),)))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativePredicateTests(unittest.TestCase):
    def test_min_max_numeric_casts_tails_groups_and_strides(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'predicate-reductions')
        for width in (1, 16, 33, 129):
            x = input_tensor('x', (3, width))
            mask = x >= 0
            outputs = tuple(getattr(mask.cast(dtype), op)(1, True)
                            for dtype in ('f32', 'i32') for op in ('min', 'max'))
            kernel = Kernel('predicate_extrema', outputs)
            for backend in ('c', 'llvm'):
                schedule = replace(Schedule(**compiler.plan(kernel, backend=backend)['schedule']),
                                   output_layout='strided')
                lowered = []
                def observed(*args, **kwargs):
                    result = horizontal(*args, **kwargs)
                    if result is not None:
                        lowered.append(True)
                    return result
                with patch('aks.sve_predicate_reduce.horizontal', side_effect=observed):
                    current = compiler.build(kernel, backend=backend, schedule=schedule)
                self.assertTrue(lowered)
                with patch('aks.sve_predicate_reduce.horizontal', return_value=None):
                    preceding = compiler.build(kernel, backend=backend, schedule=schedule)
                raw = np.zeros((3, width), 'f4')
                guards = [guarded_empty((3, 2), n.dtype.numpy_name) for n in outputs]
                scratch = guarded_empty((current.workspace_bytes,), 'u1')
                for g in guards:
                    g.array.fill(12345)
                call = current.prepare(x=raw[:, ::-1], outputs=tuple(g.array[:, ::2] for g in guards),
                                       workspace=scratch.array)
                for mode in ('true', 'false', 'mixed'):
                    raw[:] = 1. if mode == 'true' else -1.
                    if mode == 'mixed':
                        raw.flat[:] = np.resize(np.array([0., -0., -1., 1., np.nan, np.inf, -np.inf], 'f4'), raw.size)
                    inputs = dict(x=raw[:, ::-1])
                    original = raw.copy()
                    expected = kernel.interpret(**inputs)
                    previous = preceding(**inputs)
                    for _ in range(2):
                        for got, old, want in zip(call(), previous, expected):
                            np.testing.assert_array_equal(got.view('u4'), old.view('u4'))
                            np.testing.assert_array_equal(got.view('u4'), want.view('u4'))
                    for g in guards:
                        g.check()
                        np.testing.assert_array_equal(g.array[:, 1::2], 12345)
                    scratch.check()
                    np.testing.assert_array_equal(raw.view('u4'), original.view('u4'))


if __name__ == '__main__':
    unittest.main()
