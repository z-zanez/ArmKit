from types import SimpleNamespace
from contextlib import ExitStack
from copy import deepcopy
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import Buffer, Schedule, load_block, program_id, store_block
from aks.lowering import Instruction, LoopProgram, Value
from aks.vector_phases import outline, phase_pressure, profitable, walk


def fixture(width=18, extent=128):
    pg = Value('pg', 'vpred')
    vectors = [Value(f'v{i}', 'vf32') for i in range(width)]
    body = [Instruction('arm_workspace_load', v, (pg,), {'workspace': i * 64})
            for i, v in enumerate(vectors)]
    value = vectors[0]
    for i, vector in enumerate(vectors[1:]):
        result = Value(f's{i}', 'vf32')
        body.append(Instruction('arm_add', result, (pg, value, vector)))
        value = result
    body.append(Instruction('arm_workspace_store', args=(pg, value), attrs={'workspace': 0}))
    loop = Instruction('for', attrs={'iv': Value('i', 'i64'), 'extent': extent}, body=body)
    return LoopProgram(SimpleNamespace(nodes=()), Schedule(),
                       [loop, Instruction('arm_stream')], 0,
                       setup=[Instruction('arm_full_predicate', pg)], sve_bits=512)


class VectorPhaseTests(unittest.TestCase):
    def test_pressure_and_work_selection(self):
        p = fixture()
        selected = outline(p)
        phase = selected.body[0]
        self.assertEqual(phase.op, 'vector_phase')
        self.assertGreaterEqual(phase_pressure(phase)[0], 16)
        self.assertEqual(phase.args, ())
        self.assertIs(phase.body[-1], p.body[0])
        self.assertEqual(selected.workspace_bytes, p.workspace_bytes)
        for small in (fixture(4), fixture(extent=1), fixture(extent=Value('n', 'i64'))):
            self.assertIs(outline(small), small)

    def test_scalar_captures_and_vector_rematerialization(self):
        p = fixture()
        offset = Value('offset', 'i64')
        p.body[0].body[0].args += (offset,)
        phase = outline(p).body[0]
        self.assertEqual(phase.args, (offset,))
        self.assertEqual(phase.body[0].op, 'arm_full_predicate')
        p.setup[0] = Instruction('arm_workspace_load', p.setup[0].result)
        self.assertIs(outline(p), p)

    def test_escape_and_state_boundaries(self):
        p = fixture()
        p.body.append(Instruction('consume', args=(p.body[0].body[0].result,)))
        self.assertIs(outline(p), p)
        for op in ('arm_za_read', 'arm_mopa', 'arm_f64_mopa', 'arm_f64_za_read',
                   'arm_f64_za_pack_load', 'arm_f64_za_restore_output',
                   'arm_za_workspace_load_horizontal', 'arm_za_workspace_store_vertical',
                   'atomic_add', 'while'):
            p = fixture()
            p.body[0].body.append(Instruction(op))
            self.assertIs(outline(p), p)
        p = fixture()
        p.body[1].attrs['shared_za'] = True
        self.assertIs(outline(p), p)
        p = fixture()
        p.body.pop()
        self.assertIs(outline(p), p)

    def test_capture_budget_and_determinism(self):
        p = fixture()
        p.body[0].body[0].args += tuple(Value(f'arg{i}', 'i64') for i in range(17))
        self.assertIs(outline(p), p)
        p = fixture()
        self.assertEqual(outline(p), outline(p))
        self.assertFalse(any(i.op == 'vector_phase' for i in walk(p.body)))

    def test_nested_driver_retains_control_structure(self):
        p = fixture()
        p.body = [Instruction('for', attrs={'iv': Value('outer', 'i64'), 'extent': 3}, body=p.body)]
        selected = outline(p)
        self.assertEqual(selected.body[0].op, 'for')
        self.assertEqual(selected.body[0].body[0].op, 'vector_phase')
        self.assertEqual(selected.body[0].body[1].op, 'arm_stream')

    def test_constant_captures_do_not_exhaust_scalar_budget(self):
        program = fixture()
        constants = tuple(Value(f'constant_{i}', 'i64') for i in range(17))
        program.setup += [Instruction('constant', value, attrs={'value': i})
                          for i, value in enumerate(constants)]
        program.body[0].body[0].args += constants
        before = deepcopy(program)
        phase = outline(program).body[0]
        self.assertEqual(phase.op, 'vector_phase')
        self.assertEqual(phase.args, ())
        self.assertEqual(sum(i.op == 'constant' for i in phase.body), 17)
        self.assertEqual(program, before)

    def test_memory_loaded_scalar_remains_a_capture(self):
        program = fixture()
        scalar = Value('loaded', 'i64')
        program.setup.append(Instruction('workspace_load', scalar))
        program.body[0].body[0].args += (scalar,)
        phase = outline(program).body[0]
        self.assertEqual(phase.args, (scalar,))
        self.assertFalse(any(i.op == 'workspace_load' for i in phase.body))

    def test_reduction_work_counts_repeated_vector_operations(self):
        original = fixture(extent=16).body[0]
        expected = phase_pressure(Instruction('vector_phase', body=[original]))[2]
        for op in ('reduce', 'reduce_group'):
            reduction = deepcopy(original)
            reduction.op = op
            actual = phase_pressure(Instruction('vector_phase', body=[reduction]))[2]
            self.assertEqual(actual, expected)

    def test_unknown_and_zero_reduction_domains_remain_conservative(self):
        for extent in (0, Value('dynamic', 'i64')):
            reduction = fixture(extent=extent).body[0]
            reduction.op = 'reduce_group'
            self.assertEqual(phase_pressure(Instruction('vector_phase', body=[reduction]))[2], 0)

    def test_loop_invariants_share_the_simd_budget_with_vectors(self):
        program = fixture(width=15)
        scalar = Value('scale', 'f32')
        program.setup.append(Instruction('load', scalar, attrs={'input': 0}))
        # The scalar is needed again next iteration, including while all
        # fifteen vector loads are live later in the current iteration.
        program.body[0].body.insert(0, Instruction('arm_splat', Value('scale_vector', 'vf32'), (scalar,)))
        selected = outline(program)
        phase = selected.body[0]
        self.assertEqual(phase.op, 'vector_phase')
        self.assertEqual(phase.args, (scalar,))
        self.assertEqual(phase_pressure(phase)[0], 16)

    def test_branch_work_is_not_added_across_exclusive_arms(self):
        # Either arm has high pressure but insufficient work to amortize an
        # extra helper. Counting both arms would spuriously cross 256.
        left, right = fixture(extent=4), fixture(extent=4)
        flag = Value('choice', 'bool')
        a, b, result = (Value(name, 'i64') for name in ('a', 'b', 'result'))
        first = left.setup + [left.body[0], Instruction('constant', a, attrs={'value': 1})]
        second = right.setup + [right.body[0], Instruction('constant', b, attrs={'value': 2})]
        branch = Instruction('if_values', args=(flag, a, b),
            attrs={'then_count': len(first), 'results': (result,)}, body=first + second)
        phase = Instruction('vector_phase', body=[branch])
        self.assertEqual(phase_pressure(phase), (18, 1, 141))
        self.assertFalse(profitable(phase))
        conditional = Instruction('if', args=(flag,), body=left.setup + [left.body[0]])
        self.assertEqual(phase_pressure(Instruction('vector_phase', body=[conditional]))[2], 0)

    def test_reduction_carries_and_unknown_regions_fail_conservatively(self):
        program = fixture()
        loop = program.body[0]
        loop.op = 'reduce_group'
        loop.attrs['accs'] = (Value('acc', 'vf32'),)
        phase = Instruction('vector_phase', body=program.setup + [loop])
        self.assertFalse(profitable(phase))  # invalid carried-state contract
        phase.body = [Instruction('future_region', body=program.setup + [fixture().body[0]])]
        self.assertFalse(profitable(phase))


def nonlinear_chain(x: Buffer, weights: Buffer, out: Buffer):
    width = x.shape[1]
    row = program_id(0) * 16
    state = load_block(x, (row, 0), (16, width))
    for i in range(weights.shape[0]):
        matrix = load_block(weights, (i, 0, 0), (1, width, width)).reshape(width, width)
        values = (state * .01).exp()
        total = values.sum(1, keepdims=True)
        state = values.cast(weights.dtype) @ matrix + total * .001
    store_block(out, (row, 0), state)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled LX2')
class NativeVectorPhaseTests(unittest.TestCase):
    def test_automatic_and_forced_phases_guards_fresh_inputs_and_bundle(self):
        import numpy as np
        from aks import CpuTopology, bfloat16_dtype, jit
        from aks.function_bundle import load_function
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'vector-phases'
        compiler = Compiler(cache_dir=root / 'cache')
        cpus = CpuTopology.host().select(2, policy='single-numa')
        rng = np.random.default_rng(26102703)
        with NativePool(2, cpus=cpus, compiler=compiler) as pool:
            for dtype in ('bf16', 'f16'):
                storage = bfloat16_dtype() if dtype == 'bf16' else 'f2'
                with self.subTest(dtype=dtype), ExitStack() as lifetime:
                    x = guarded_copy(rng.normal(0, .2, (4093, 65)).astype('f4'))
                    weights = guarded_copy(rng.normal(0, .01, (4, 65, 65)).astype(storage))
                    calls, outputs, guards = [], [], [x, weights]
                    for mode in ('disabled', 'forced', 'automatic'):
                        out = guarded_empty(x.array.shape, 'f4')
                        fn = lifetime.enter_context(jit(nonlinear_chain, compiler=compiler, pool=pool, backend='llvm'))
                        with ExitStack() as selection:
                            if mode == 'disabled':
                                selection.enter_context(patch('aks.vector_phases.outline', side_effect=lambda p: p))
                            elif mode == 'forced':
                                selection.enter_context(patch('aks.vector_phases.profitable', return_value=True))
                            compiled = fn[256].compile(x.array, weights.array, out.array)
                        source = compiled.get_kernel_source()
                        if mode != 'automatic':
                            self.assertEqual('aks_vector_phase_' in source, mode == 'forced')
                        scratch = guarded_empty((compiled.workspace_bytes,), 'u1')
                        calls.append(lifetime.enter_context(compiled.prepare(
                            x.array, weights.array, out.array, workspace=scratch.array)))
                        outputs.append(out.array)
                        guards.extend((out, scratch))
                    for _ in range(2):
                        x.array[...] *= -1
                        for call in calls:
                            call()
                        np.testing.assert_array_equal(outputs[0].view('u4'), outputs[1].view('u4'))
                        np.testing.assert_array_equal(outputs[0].view('u4'), outputs[2].view('u4'))
                        expected = x.array.astype('f8')
                        for weight in weights.array:
                            values = np.exp(expected * .01)
                            expected = (values.astype(storage).astype('f8') @ weight.astype('f8')
                                        + values.sum(-1, keepdims=True) * .001).astype('f4').astype('f8')
                        self.assertLess(np.linalg.norm(outputs[1] - expected) / np.linalg.norm(expected), .006)
                        for guard in guards:
                            guard.check()
                        weights.check(unchanged=True)
                    destination = root / (dtype + '-bundle')
                    calls[1].export(destination)
                    x.array[...] *= -1
                    calls[0]()
                    with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('recompiled')):
                        loaded = lifetime.enter_context(load_function(destination))
                        loaded(x.array, weights.array, outputs[1])
                    np.testing.assert_array_equal(outputs[0].view('u4'), outputs[1].view('u4'))


if __name__ == '__main__':
    unittest.main()
