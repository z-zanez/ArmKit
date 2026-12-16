"""Lazy branches must not acquire speculative failures or numerical effects."""
import unittest
import os
from dataclasses import replace
from pathlib import Path

from aks import Buffer, Kernel, input_tensor, kernel, load, load_block, program_id, store_block
from aks.grid_context import grid_scope
from aks.grid_shared_packing import plan
from aks.source_memory import buffer_input


def projection(x: Buffer, w: Buffer, z: Buffer, out: Buffer, choose, steps=3, mode='plain'):
    first = program_id(0) * 16
    state = load_block(x, (first, 0), (16, 31))
    if choose:
        if mode == 'bad-root':
            unused = load(w, 31 * 31)
        for step in range(steps):
            if mode == 'bad-loop':
                unused = load(w, 31 * 31)
            weight = load_block(w, (0, 0), (31, 31))
            if mode == 'cast':
                weight = weight.cast('bf16')
            state = (state.cast('bf16') @ weight) * .125
            if mode == 'mutable':
                store_block(w, (0, 0), weight)
    else:
        for step in range(steps):
            weight = load_block(z, (0, 0), (31, 31))
            if mode == 'cast':
                weight = weight.cast('bf16')
            state = (state.cast('bf16') @ weight) * .25
    store_block(out, (first, 0), state)


def nested(x: Buffer, w: Buffer, z: Buffer, out: Buffer, choose, other):
    first = program_id(0) * 16
    state = load_block(x, (first, 0), (16, 31))
    if choose:
        if other:
            for step in range(3):
                weight = load_block(w, (0, 0), (31, 31))
                state = (state.cast('bf16') @ weight) * .125
        else:
            state = state + 1.
    else:
        for step in range(3):
            weight = load_block(z, (0, 0), (31, 31))
            state = (state.cast('bf16') @ weight) * .25
    store_block(out, (first, 0), state)


def trace(*, mode='plain', steps=3, grid=(9,)):
    dtype = 'f32' if mode == 'cast' else 'bf16'
    with grid_scope(grid):
        return kernel(projection).trace(buffer_input('x', (139, 31)),
            buffer_input('w', (31, 31), dtype), buffer_input('z', (31, 31), dtype),
            buffer_input('out', (139, 31)), input_tensor('choose', (), 'bool'),
            steps=steps, mode=mode)


class ConditionalSharedReadTests(unittest.TestCase):
    def test_both_branches_and_serialized_scopes(self):
        graph = trace()
        for value in (graph, Kernel.from_json(graph.to_json())):
            records = plan(value, (9,), floating=True)
            self.assertEqual(len(records), 2)
            self.assertEqual(len({r.scope for r in records}), 2)
            self.assertEqual({tuple(n.attr('name') for n in r.inputs if n.op == 'buffer_input')
                              for r in records}, {('w',), ('z',)})

    def test_nested_conditionals_and_nonmatrix_branch(self):
        with grid_scope((9,)):
            graph = kernel(nested).trace(buffer_input('x', (139,31)),
                buffer_input('w', (31,31), 'bf16'), buffer_input('z', (31,31), 'bf16'),
                buffer_input('out', (139,31)), input_tensor('choose', (), 'bool'),
                input_tensor('other', (), 'bool'))
        self.assertEqual(len(plan(graph, (9,))), 2)

    def test_nonselected_failures_and_mutations_are_not_hoisted(self):
        for mode in ('bad-root', 'bad-loop', 'mutable'):
            with self.subTest(mode=mode):
                notes = []
                self.assertEqual(plan(trace(mode=mode), (9,), diagnostics=notes, floating=True), ())
                self.assertTrue(notes)

    def test_zero_unknown_and_empty_iteration_domains(self):
        for steps in (0, -1, input_tensor('steps', (), 'i32')):
            with self.subTest(steps=steps):
                self.assertEqual(plan(trace(steps=steps), (9,), floating=True), ())
        self.assertEqual(plan(trace(grid=(0,)), (0,), floating=True), ())
        self.assertEqual(plan(trace(grid=(1,)), (1,), floating=True), ())

    def test_floating_conversion_is_not_speculated(self):
        graph = trace(mode='cast')
        self.assertEqual(plan(graph, (9,), floating=True), ())


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled LX2 required')
class ConditionalSharedNativeTests(unittest.TestCase):
    def test_backends_branches_guards_and_exported_replay(self):
        import numpy as np
        from unittest.mock import patch
        from aks import CpuTopology, FunctionBundle, bfloat16_dtype, jit
        from aks.grid_shared_launch import compile_shared_grid
        from aks.grid_shared_packing import lower
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty

        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'conditional-shared'
        root.mkdir(parents=True, exist_ok=True)
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(110255)
        with NativePool(2, cpus=CpuTopology.host().select(2, policy='single-numa'), compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                x = guarded_copy(rng.normal(0,.3,(139,31)).astype('f4'))
                weights = [guarded_copy(rng.normal(0,.1,(31,31)).astype(bfloat16_dtype())) for _ in range(2)]
                out = guarded_empty(x.array.shape, 'f4')
                choose = np.array(True)
                args = (x.array, *(w.array for w in weights), out.array, choose)
                with jit(projection, compiler=compiler, pool=pool, backend=backend) as fn:
                    ordinary = replace(fn[(9,)].compile(*args), _shared=None)
                    layout = lower(ordinary.kernel, ordinary.core.schedule, pool.target, ordinary.grid)
                    self.assertIsNotNone(layout)
                    shared = compile_shared_grid(ordinary, _plan=layout)
                    scratch = guarded_empty(shared.workspace_bytes + 4, 'u1')
                    with ordinary.prepare(*args) as baseline, shared.prepare(*args, workspace=scratch.array[4:]) as call:
                        for replay in range(3):
                            if replay == 2:
                                bits = np.array([0,0x80000000,1,0x7f800000,0xff800000,0x7fc12345], 'u4')
                                x.array[...] = np.resize(bits.view('f4'), x.array.shape)
                            for selected in (False, True):
                                choose[...] = selected
                                baseline()
                                expected = out.array.copy()
                                out.array.fill(np.nan)
                                call()
                                np.testing.assert_array_equal(expected.view('u4'), out.array.view('u4'))
                            if replay == 0:
                                x.array[...] *= -.5
                                for w in weights:
                                    w.array[...] = -w.array
                    path = shared.export(root / ('bundle-' + backend))
                    with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('replay compiled')):
                        with FunctionBundle(path).load(pool=pool) as loaded:
                            out.array.fill(np.nan)
                            loaded(*args)
                            np.testing.assert_array_equal(expected.view('u4'), out.array.view('u4'))
                    for guard in (x, *weights, out, scratch):
                        guard.check()


if __name__ == '__main__':
    unittest.main()
