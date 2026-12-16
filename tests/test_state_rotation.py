from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, for_loop, input_tensor, while_loop
from aks.arm import lower_sve
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower
from test_control_flow import coupled_kernel, coupled_reference, walk
from test_while import nested_kernel, nested_reference
from test_workspace_reuse import check_plan


def fixtures():
    values = (np.arange(57, dtype='f4').reshape(3, 19) % 9)[:, ::-1]
    for count in (-2147483648, -3, -2, 0, 1, 2, 3, 7):
        yield coupled_kernel(values.shape), dict(x=values, y=values / 8, count=np.array(count, 'i4')), coupled_reference(values, values / 8, count)
    graph = nested_kernel()
    for start, end in ((0, 0), (0, 1), (0, 2), (1, 4)):
        yield graph, dict(x=values, start=np.array(start, 'i4'), limit=np.array(end, 'i4')), nested_reference(values, start, end)
    x, index = input_tensor('x', (19,)), input_tensor('index', (19,), 'i32')
    count = input_tensor('count', (), 'i32')
    result = for_loop(count, x, lambda i, s, ix: s.scatter(ix, s.gather(ix, other=0) * .5, reduction='add'), captures=(index,))
    graph = Kernel('rotation_indexed', result)
    indexes = np.array([3, 0, 3, -1, 18, 19, 7, 3, 1] + list(range(10)), 'i4')
    for iterations in (0, 1, 2, 3):
        original = np.arange(19, dtype='f4')[::-1]
        expected = original.copy()
        for _ in range(iterations):
            old = expected.copy()
            for pos in indexes:
                if 0 <= pos < 19: expected[pos] += old[pos] * .5
        yield graph, dict(x=original, index=indexes, count=np.array(iterations, 'i4')), (expected,)
    for dtype, storage in (('i8', 'i1'), ('u8', 'u1'), ('i32', 'i4'), ('f16', 'f2'), ('bf16', 'bf16'), ('f32', 'f4'), ('f64', 'f8'), ('bool', '?')):
        if storage == 'bf16':
            from aks import bfloat16_dtype
            try: storage = bfloat16_dtype()
            except ImportError: continue
        x = input_tensor('x', (19,), dtype)
        start = input_tensor('start', (), 'i32')
        count = input_tensor('count', (), 'i32')
        original = (np.arange(19) % 5).astype(storage)
        if dtype == 'bool': update = lambda s: ~s
        elif dtype in ('f16', 'bf16'): update = lambda s: s * .5 + .125
        else: update = lambda s: s + 1
        loop = for_loop(count, x, lambda i, s: update(s))
        state = while_loop(lambda i, s, end: i < end, (start, loop), lambda i, s, end: (i + 1, update(s)), captures=(count,))
        graph = Kernel('rotation_typed_' + dtype, state)
        for iterations in (0, 1, 2, 3):
            expected = original.copy()
            for _ in range(iterations * 2):
                if dtype in ('f16', 'bf16'):
                    expected = (expected.astype('f4') * .5).astype(storage)
                    expected = (expected.astype('f4') + .125).astype(storage)
                else: expected = update(expected).astype(storage)
            yield graph, dict(x=original, start=np.array(0, 'i4'), count=np.array(iterations, 'i4')), (np.array(iterations, 'i4'), expected)
    # Empty states share zero-byte allocation bases but must not rotate other slots.
    x = input_tensor('x', (0,))
    start = input_tensor('start', (), 'i32')
    graph = Kernel('rotation_empty', while_loop(lambda s, i: i < 3, (x, start), lambda s, i: (s + 1, i + 1)))
    yield graph, dict(x=np.empty(0, 'f4'), start=np.array(0, 'i4')), (np.empty(0, 'f4'), np.array(3, 'i4'))


def schedules(graph):
    for engine in ('scalar', 'sve'):
        if engine == 'sve' and any(n.dtype.value == 'f64' for n in graph.semantic_nodes): continue
        for reuse in (False, True):
            yield Schedule(matrix_engine=engine, tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32),
                           state_rotation=True, workspace_reuse=reuse)


def program_for(graph, schedule):
    if schedule.matrix_engine == 'scalar': return lower(graph, schedule)
    return lower_sve(graph, schedule, Target('aarch64-linux-gnu', features=('sve',), sve_bits=512))


class StateRotationTests(unittest.TestCase):
    def test_schedule_validation_and_identity(self):
        self.assertNotIn('state_rotation', Schedule().to_dict())
        for bad in (1, None, 'yes'):
            with self.assertRaises(ValueError): Schedule(state_rotation=bad)
        self.assertEqual(Schedule(**Schedule(state_rotation=True).to_dict()), Schedule(state_rotation=True))

    def test_fixtures_reference_and_both_emitters(self):
        seen = set()
        for graph, arrays, expected in fixtures():
            for actual, ref in zip(graph.interpret(**arrays), expected):
                self.assertEqual(actual.shape, ref.shape)
                self.assertEqual(actual.dtype, ref.dtype)
                np.testing.assert_array_equal(actual, ref)
            if graph.digest in seen: continue
            seen.add(graph.digest)
            for schedule in schedules(graph):
                program = program_for(graph, schedule)
                if schedule.workspace_reuse: check_plan(self, program.workspace_plan)
                emitters = (CEmitter, LLVMEmitter) if schedule.matrix_engine == 'scalar' else (ArmCEmitter, ArmLLVMEmitter)
                for emitter in emitters: emitter().emit(program)

    def test_counted_copy_back_is_eliminated(self):
        for schedule in schedules(coupled_kernel((3, 19))):
            graph = coupled_kernel((3, 19))
            # Isolate rotation when coordinate-local fusion can eliminate both slots.
            with patch('aks.loop_state.fused_state_plan', return_value=()):
                baseline = program_for(graph, replace(schedule, state_rotation=False))
                rotated = program_for(graph, schedule)
            def updates(program):
                loop = next(i for i in program.body if i.op == 'for' and hasattr(i.attrs['extent'], 'name'))
                return sum(i.op in ('workspace_store', 'arm_workspace_store', 'arm_workspace_store_i32') for i in walk(loop.body))
            self.assertEqual(updates(rotated) * 2, updates(baseline))
            self.assertEqual(rotated.workspace_bytes, baseline.workspace_bytes)

    def test_while_phase_and_dynamic_gather(self):
        graph = next(g for g, _, _ in fixtures() if g.name == 'rotation_indexed')
        program = program_for(graph, Schedule(matrix_engine='sve', tile=(1, 16, 1), state_rotation=True, workspace_reuse=True))
        gathers = [i for i in walk(program.body) if i.op == 'arm_gather' and i.attrs.get('dynamic_workspace')]
        self.assertTrue(gathers)
        self.assertTrue(all(len(i.args) == 5 for i in gathers))
        x = input_tensor('x', (), 'i32')
        values = input_tensor('values', (19,))
        graph = Kernel('while_phase', while_loop(lambda s, v: s < 3, (x, values),
                                                lambda s, v: (s + 1, v + v.sum())))
        program = lower(graph, Schedule(state_rotation=True))
        self.assertIn('phi i1 [false', LLVMEmitter().emit(program))
        self.assertIn('= false;', CEmitter().emit(program))

    def test_scalar_only_regions_retain_fixed_slots(self):
        for shape in ((), (1,)):
            x = input_tensor('x', shape, 'i32')
            if shape:
                result = for_loop(3, x, lambda i, s: s + 1)
            else:
                result = while_loop(lambda s: s < 3, x, lambda s: s + 1)
            graph = Kernel('fixed_scalar', result)
            for emitter in (CEmitter, LLVMEmitter):
                self.assertEqual(emitter().emit(lower(graph)),
                                 emitter().emit(lower(graph, Schedule(state_rotation=True))))

    def test_c_reuse_disables_type_based_alias_assumptions(self):
        from aks.runtime import Compiler
        compiler = Compiler.__new__(Compiler)
        compiler.identity = dict(triple='aarch64-linux-gnu', version='BiSheng clang 17.0.6')
        graph = coupled_kernel((3, 19))
        for backend in ('llvm', 'c'):
            for reuse in (False, True):
                _, flags, metadata = compiler._source(graph, backend, Schedule(workspace_reuse=reuse), None)
                self.assertEqual('-fno-strict-aliasing' in flags, backend == 'c' and reuse)
                self.assertEqual(flags, metadata['flags'])


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeStateRotationTests(unittest.TestCase):
    def test_numerics_guards_replay_and_aot(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'state-rotation'
            compiler = Compiler(cache_dir=root)
            prepared, records = {}, {}
            for graph, arrays, expected in fixtures():
                for backend in ('llvm', 'c'):
                    for schedule in schedules(graph):
                        key = (graph.digest, backend, schedule.matrix_engine, schedule.workspace_reuse)
                        if key not in prepared:
                            built = compiler.build(graph, backend=backend, schedule=schedule)
                            baseline = compiler.build(graph, backend=backend, schedule=replace(schedule, state_rotation=False))
                            name = f'{graph.name}-{backend}-{schedule.matrix_engine}-{int(schedule.workspace_reuse)}'
                            path = root / ('bundle-' + name)
                            export_bundle(built, path)
                            loaded = OperatorBundle(path).load()
                            prepared[key] = (loaded, baseline)
                            records[key] = dict(name=name, cases=0, backend=backend, engine=schedule.matrix_engine,
                                                reuse=schedule.workspace_reuse, library_sha256=built.metadata['library_sha256'],
                                                baseline_sha256=baseline.metadata['library_sha256'], workspace_bytes=built.workspace_bytes)
                        loaded, baseline = prepared[key]
                        originals = {k: v.copy() for k, v in arrays.items()}
                        scratch = np.full(loaded.workspace_bytes + 128, 165, 'u1')
                        guards = [np.full(ref.size + 32, 1, ref.dtype) for ref in expected]
                        outputs = tuple(b[16:-16].reshape(r.shape) for b, r in zip(guards, expected))
                        call = loaded.prepare(workspace=scratch[64:-64], outputs=outputs, **arrays)
                        for _ in range(2):
                            for actual, ref in zip(call(), expected):
                                np.testing.assert_array_equal(actual, ref, err_msg=f'{graph.name}/{backend}/{schedule}')
                            for actual, ref in zip(baseline(**arrays), expected): np.testing.assert_array_equal(actual, ref)
                            for backing in guards:
                                np.testing.assert_array_equal(backing[:16], 1)
                                np.testing.assert_array_equal(backing[-16:], 1)
                            np.testing.assert_array_equal(scratch[:64], 165)
                            np.testing.assert_array_equal(scratch[-64:], 165)
                        for name in arrays: np.testing.assert_array_equal(arrays[name], originals[name])
                        records[key]['cases'] += 1
            report = dict(status='passed', records=list(records.values()), replay=2, input_immutability=True,
                          output_guards=32, workspace_guards=128)
            (root / 'report.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__': unittest.main()
