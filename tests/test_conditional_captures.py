"""Branch captures vectorize arithmetic without changing private conversions."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Buffer, Kernel, Schedule, Target, cond, input_tensor, load_block, store_block
from aks import conditional_captures
from aks.arm import lower_sve
from aks.arm_codegen import ArmLLVMEmitter
from aks.lowering import Lowerer
from aks.vector_phases import walk


def previous():
    return patch.object(conditional_captures, 'lower', Lowerer.copy_to_materialized)


def fixture(width=33):
    x, flag = input_tensor('x', (width,)), input_tensor('flag', (), 'bool')
    return Kernel('branch_capture_exp', cond(flag, lambda c: c * .5,
        lambda c: c * .25, captures=(x.exp(),)))


def snapshot(a: Buffer, out: Buffer, flag):
    saved = load_block(a, (0,), a.shape)
    if flag:
        value = saved.cast('f32')
    else:
        value = saved.cast('f32')
    store_block(out, (0,), value)


class ConditionalCaptureTests(unittest.TestCase):
    def test_tensor_math_vectorizes_inside_branch(self):
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1))
        for width in (0, 1, 17, 33):
            graph = fixture(width)
            with previous(): old = lower_sve(graph, schedule, target)
            new = lower_sve(graph, schedule, target)
            if width <= 1:
                self.assertEqual(ArmLLVMEmitter().emit(old), ArmLLVMEmitter().emit(new))
                continue
            self.assertIn('exp', [i.op for i in walk(old.body)])
            self.assertNotIn('exp', [i.op for i in walk(new.body)])
            self.assertEqual(new.setup, [])
            branch = next(i for i in new.body if i.op == 'if_values')
            yes, no = branch.body[:branch.attrs['then_count']], branch.body[branch.attrs['then_count']:]
            for part in (yes, no):
                self.assertIn('arm_fexpa', [i.op for i in walk(part)])

    def test_private_half_boundary_is_scoped(self):
        class Driver:
            region_vectorize = True
            region_values = {}
            def copy_to_materialized(self, source, destination):
                assert self._conditional_capture_conversion
                return ['vector']
        driver = Driver()
        for dtype in ('f16', 'bf16', 'f32'):
            leaf = input_tensor('leaf', (17,), dtype)
            source = leaf.cast('f32').exp()
            destination = input_tensor('capture', (17,))
            for storage in (dtype, 'f32'):
                driver.materialized = {leaf: (0, storage)}
                with patch.object(Lowerer, 'copy_to_materialized', return_value=['scalar']):
                    self.assertEqual(conditional_captures._lower(driver, source, destination), ['vector'])
                    self.assertFalse(driver._conditional_capture_conversion)
                    self.assertFalse(hasattr(driver, 'direct_read_views'))
        driver.emit = lambda body, op, dtype, *args: op
        for dtype, expected in (('f16', 'arm_half_round'), ('bf16', 'arm_bfloat_round'), ('f32', 'unchanged')):
            node = input_tensor('leaf', (17,), dtype)
            self.assertEqual(conditional_captures.convert_private_load(driver, node, None, 'unchanged', []), 'unchanged')
            driver._conditional_capture_conversion = True
            self.assertEqual(conditional_captures.convert_private_load(driver, node, None, 'unchanged', []), expected)
            driver._conditional_capture_conversion = False


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native worker')
class NativeConditionalCaptureTests(unittest.TestCase):
    def test_exp_replay_tail_and_guards(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'conditional-captures')
        schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1), workspace_reuse=True)
        rng = np.random.default_rng(110240)
        for backend in ('c', 'llvm'):
            graph = fixture()
            with previous(): old = compiler.build(graph, backend=backend, schedule=schedule).native(compiler)
            new = compiler.build(graph, backend=backend, schedule=schedule).native(compiler)
            x, flag = guarded_copy(np.zeros(33, 'f4')), np.array(False)
            out = [guarded_empty((33,), 'f4') for _ in range(2)]
            scratch = [guarded_empty(e.workspace_bytes, 'u1') for e in (old, new)]
            calls = [e.prepare(x=x.array, flag=flag, outputs=(o.array,), workspace=s.array)
                     for e, o, s in zip((old, new), out, scratch)]
            for selected in (False, True, False, True):
                flag[...] = selected
                x.array[...] = rng.uniform(-4, 4, 33)
                for s in scratch: s.array.fill(173)
                for call in calls: call()
                expected = np.exp(x.array.astype('f8')) * (.5 if selected else .25)
                for o in out:
                    np.testing.assert_allclose(o.array, expected, rtol=2e-6, atol=1e-7)
                for guard in (x, *out, *scratch): guard.check()

    def test_half_snapshot_encodings_keep_conversion(self):
        from contextlib import ExitStack, nullcontext
        from aks import bfloat16_dtype, jit
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'conditional-half-bits')
        for backend in ('c', 'llvm'):
            for dtype in ('f2', bfloat16_dtype()):
                a, flag = guarded_empty((65536,), dtype), np.array(True)
                a.array.view('u2')[...] = np.arange(65536, dtype='u2')
                out = [guarded_empty((65536,), 'f4') for _ in range(2)]
                with ExitStack() as lifetime:
                    calls = []
                    for active, o in zip((False, True), out):
                        with nullcontext() if active else previous():
                            entry = lifetime.enter_context(jit(snapshot, compiler=compiler, backend=backend))
                            calls.append(lifetime.enter_context(entry.prepare(a.array, o.array, flag)))
                    for selected in (True, False):
                        flag[...] = selected
                        for call in calls: call()
                        np.testing.assert_array_equal(out[0].array.view('u4'), out[1].array.view('u4'))
                        for guard in (a, *out): guard.check()


if __name__ == '__main__':
    unittest.main()
