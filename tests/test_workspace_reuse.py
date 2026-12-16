from dataclasses import replace
import json
import os
import random
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor, kernel
from aks.arm import lower_sme, lower_sve
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import Instruction, LoopProgram, Value, lower
from aks.workspace import plan_workspace


@kernel
def reuse_chain(x):
    first = x.cumsum(1)
    second = (first * .5).cumsum(1)
    third = (second * .125).cumsum(1)
    return third


@kernel
def reuse_shared(x):
    first = x.cumsum(1)
    second = (first * .5).cumsum(1)
    third = (second * .125).cumsum(1)
    return first, third


@kernel
def reuse_regions(x, count, flag):
    state = x
    for i in range(count):
        prefix = state.cumsum(1)
        later = (prefix * .125).cumsum(1)
        state = later / 32
    if flag:
        state = state.cumsum(1) * .125
    else:
        state = (-state).cumsum(1) * .25
    steps = 0
    while state.abs().max(1).max() > 2 and steps < 20:
        state = state * .5
        steps += 1
    return state, steps


@kernel
def reuse_states(x, count):
    left, right = x, x * .25
    for i in range(count):
        for j in range(2):
            left, right = right.cumsum(1) * .125, left.cumsum(1) * .25
    steps = 0
    while left.abs().max(1).max() > 1 and steps < 16:
        left, right = right * .5, left * .25
        steps += 1
    return left, right, steps


def chain_reference(x):
    first = np.cumsum(x, axis=1)
    second = np.cumsum(first * .5, axis=1)
    return first, np.cumsum(second * .125, axis=1)


def regions_reference(x, count, flag):
    state = x.copy()
    for _ in range(max(count, 0)):
        state = np.cumsum(np.cumsum(state, axis=1) * .125, axis=1) / 32
    state = np.cumsum(state, axis=1) * .125 if flag else np.cumsum(-state, axis=1) * .25
    steps = 0
    while np.max(np.abs(state)) > 2 and steps < 20:
        state *= .5
        steps += 1
    return state, np.array(steps, 'i4')


def check_plan(test, plan):
    allocations = {row['base']: row for row in plan['allocations']}
    test.assertLessEqual(plan['allocated_bytes'], plan['original_bytes'])
    for base, row in allocations.items():
        if row['accessed']:
            test.assertLessEqual(row['offset'] + row['size'], plan['allocated_bytes'])
    for a, b in plan['interference']:
        left, right = allocations[a], allocations[b]
        if left['size'] and right['size']:
            test.assertTrue(left['offset'] + left['size'] <= right['offset'] or
                            right['offset'] + right['size'] <= left['offset'])


class WorkspaceReuseTests(unittest.TestCase):
    def test_native_fixture_references_and_lowering(self):
        fixture = NativeWorkspaceReuseTests()

        def check(graph, arrays, expected, backend, engine, category):
            for actual, ref in zip(graph.interpret(**arrays), expected):
                self.assertEqual(actual.dtype, ref.dtype)
                self.assertEqual(actual.shape, ref.shape)
                np.testing.assert_array_equal(actual, ref)
            schedule = Schedule(matrix_engine=engine, workspace_reuse=True,
                                tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
            target = Target('aarch64-linux-gnu', features=('sve', 'sve2', 'sme', 'sme-f32f32', 'sme-i8i32', 'sme-f16f32'),
                            sve_bits=512, sme_bits=512)
            program = (lower(graph, schedule) if engine == 'scalar' else
                       (lower_sve if engine == 'sve' else lower_sme)(graph, schedule, target))
            check_plan(self, program.workspace_plan)
            emitter = (LLVMEmitter if backend == 'llvm' else CEmitter) if engine == 'scalar' else (
                ArmLLVMEmitter if backend == 'llvm' else ArmCEmitter)
            emitter().emit(program)
        fixture.check_case = check
        fixture.test_scatter_gather_partial_updates()
        fixture.test_pinned_sme_workspace()
        fixture.test_nested_simultaneous_states()
        try:
            import ml_dtypes
        except ImportError:
            return
        fixture.test_typed_scans_and_empty_outputs()

    def test_randomized_control_flow_against_independent_memory_execution(self):
        # This interpreter executes byte addresses, not allocation identities or
        # the allocator's interference graph, so aliasing changes are observable.
        def execute(program):
            memory, values, observed = {}, {}, []

            def block(body):
                for ins in body:
                    if ins.op == 'constant': values[ins.result.name] = ins.attrs['value']
                    elif ins.op == 'workspace_store':
                        memory[values[ins.args[0].name]] = values[ins.args[1].name]
                    elif ins.op == 'workspace_load':
                        value = memory[values[ins.args[0].name]]
                        values[ins.result.name] = value
                        observed.append(value)
                    elif ins.op == 'for':
                        for _ in range(ins.attrs['extent']): block(ins.body)
                    elif ins.op == 'if':
                        if ins.attrs['taken']: block(ins.body)
                    elif ins.op == 'while':
                        split = ins.attrs['condition_count']
                        for _ in range(ins.attrs['iterations']):
                            block(ins.body[:split])
                            block(ins.body[split:])
                        block(ins.body[:split])
                    else: raise AssertionError(ins.op)
            block(program.setup + program.body)
            return observed

        for seed in range(80):
            rng, serial = random.Random(seed), 0
            buffers = {i * 64: dict(size=64, pinned=(i == 0 and seed % 2 == 0)) for i in range(6)}

            def access(base, cell=0, value=None):
                nonlocal serial
                serial += 1
                address, result = Value('a' + str(serial), 'i64'), Value('r' + str(serial), 'i32')
                body = [Instruction('constant', address, attrs=dict(value=base + cell,
                    _workspace_base=base, _workspace_addend=cell))]
                if value is None: body.append(Instruction('workspace_load', result, (address,)))
                else:
                    body.extend([Instruction('constant', result, attrs=dict(value=value)),
                                 Instruction('workspace_store', args=(address, result))])
                return body

            def define(base):
                return [Instruction('workspace_begin', attrs={'buffer': base})] + sum(
                    (access(base, cell, rng.randrange(100000)) for cell in (0, 8)), [])

            setup = define(0)
            body = []
            for epoch in range(8):
                inner = access(0, 8)
                for base in rng.sample([64, 128, 192], 3):
                    inner += define(base) + access(base) + access(base, 8)
                    inner += access(0, 0, epoch)  # Partial store cannot kill cell 8.
                branch = define(256) + access(256) + access(0, 8)
                inner += [Instruction('if', attrs={'taken': rng.choice([False, True])}, body=branch)]
                if epoch % 2:
                    condition = define(320) + access(320) + access(0, 8)
                    body.append(Instruction('while', attrs=dict(condition_count=len(condition),
                        iterations=rng.randrange(4)), body=condition + inner))
                else: body.append(Instruction('for', attrs={'extent': rng.randrange(4)}, body=inner))
            body += access(0, 8)
            graph = Kernel('random_liveness', input_tensor('x', ()))
            original = LoopProgram(graph, Schedule(), body, 0, setup, 384)
            plain = plan_workspace(original, buffers)
            compact = plan_workspace(replace(original, schedule=Schedule(workspace_reuse=True)), buffers)
            check_plan(self, compact.workspace_plan)
            self.assertEqual(execute(plain), execute(compact), seed)

    def test_schedule_and_chain_lifetimes(self):
        self.assertNotIn('workspace_reuse', Schedule().to_dict())
        with self.assertRaises(ValueError): Schedule(workspace_reuse=1)
        for shape in ((3, 19), (7, 33), (1, 1)):
            graph = reuse_chain.trace(input_tensor('x', shape))
            plain = lower(graph)
            compact = lower(graph, Schedule(workspace_reuse=True))
            self.assertLess(compact.workspace_bytes, plain.workspace_bytes)
            check_plan(self, compact.workspace_plan)
            shared = reuse_shared.trace(input_tensor('x', shape))
            self.assertEqual(lower(shared).workspace_bytes,
                             lower(shared, Schedule(workspace_reuse=True)).workspace_bytes)
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
            schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1))
            vector = lower_sve(graph, replace(schedule, workspace_reuse=True), target)
            self.assertLess(vector.workspace_bytes, lower_sve(graph, schedule, target).workspace_bytes)
            check_plan(self, vector.workspace_plan)

    def test_structured_backedges_and_partial_writes(self):
        graph = Kernel('liveness', input_tensor('x', ()))
        buffers = {i * 64: dict(size=64, pinned=False) for i in range(4)}
        counter = 0

        def access(base, write=False):
            nonlocal counter
            counter += 1
            address, value = Value('p' + str(counter), 'i64'), Value('v' + str(counter), 'i32')
            result = [Instruction('constant', address, attrs=dict(value=base, _workspace_base=base))]
            if write:
                result += [Instruction('constant', value, attrs=dict(value=7)),
                           Instruction('workspace_store', args=(address, value))]
            else: result += [Instruction('workspace_load', value, (address,))]
            return result

        def begin(base): return Instruction('workspace_begin', attrs={'buffer': base})

        # Buffer 0 crosses the loop backedge; scratch 64 and 128 are redefined
        # before use each iteration. A partial overwrite must not kill buffer 0.
        body = access(0) + [begin(64)] + access(64, True) + access(64)
        body += [begin(128)] + access(128, True) + access(128) + access(0, True)
        outer = [begin(0)] + access(0, True)
        outer += [Instruction('for', attrs=dict(iv=Value('i', 'i64'), extent=3), body=body)]
        outer += access(0) + [begin(192)] + access(192, True) + access(192)
        program = plan_workspace(LoopProgram(graph, Schedule(workspace_reuse=True), outer, 0,
                                             workspace_bytes=256), buffers)
        check_plan(self, program.workspace_plan)
        rows = {r['base']: r for r in program.workspace_plan['allocations']}
        self.assertEqual(rows[64]['offset'], rows[128]['offset'])
        self.assertNotEqual(rows[0]['offset'], rows[64]['offset'])
        self.assertEqual(program.workspace_bytes, 128)
        with self.assertRaisesRegex(ValueError, 'untracked workspace'):
            plan_workspace(LoopProgram(graph, Schedule(workspace_reuse=True), [Instruction(
                'workspace_load', Value('bad', 'i32'), (Value('unknown', 'i64'),))], 0), buffers)

    def test_regions_types_and_codegen_both_backends(self):
        from test_while import nested_kernel
        from test_control_flow import coupled_kernel
        graphs = [nested_kernel(), coupled_kernel((3, 19)),
                  reuse_regions.trace(input_tensor('x', (3, 19)), input_tensor('count', (), 'i32'),
                                      input_tensor('flag', (), 'bool'))]
        for dtype in ('i8', 'u8', 'i32', 'f16', 'bf16', 'f32', 'f64'):
            x = input_tensor('x', (3, 19), dtype)
            graphs.append(Kernel('typed_reuse', x.cumsum(1).cumsum(1).cumsum(1)))
        for graph in graphs:
            program = lower(graph, Schedule(workspace_reuse=True))
            check_plan(self, program.workspace_plan)
            for emitter in (CEmitter, LLVMEmitter):
                self.assertNotIn('workspace_begin', emitter().emit(program))
            if any(node.dtype.value == 'f64' for node in graph.nodes): continue
            for bits in (128, 512, 2048):
                target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
                program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(1, bits // 32, 1), workspace_reuse=True), target)
                check_plan(self, program.workspace_plan)
                for emitter in (ArmCEmitter, ArmLLVMEmitter): emitter().emit(program)

    def test_sme_packing_is_pinned(self):
        for dtype, feature in (('f32', 'sme-f32f32'), ('i8', 'sme-i8i32'), ('f16', 'sme-f16f32')):
            x, rhs = input_tensor('x', (17, 19), dtype), input_tensor('rhs', (19, 33), dtype)
            graph = Kernel('pinned_reuse', x @ rhs)
            target = Target('aarch64-linux-gnu', features=('sve', 'sve2', 'sme', feature), sve_bits=512, sme_bits=512)
            plain = lower_sme(graph, Schedule(matrix_engine='sme'), target)
            compact = lower_sme(graph, Schedule(matrix_engine='sme', workspace_reuse=True), target)
            check_plan(self, compact.workspace_plan)
            self.assertEqual(plain.workspace_bytes, compact.workspace_bytes)
            self.assertTrue(all(r['pinned'] for r in compact.workspace_plan['allocations']))
            for emitter in (ArmCEmitter, ArmLLVMEmitter):
                self.assertEqual(emitter().emit(plain), emitter().emit(compact))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native job required')
class NativeWorkspaceReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'workspace-reuse'
        cls.compiler = Compiler(cache_dir=cls.root)
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def check_case(self, graph, arrays, expected, backend, engine, category):
        from aks import OperatorBundle, export_bundle
        schedule = Schedule(matrix_engine=engine, workspace_reuse=True,
                            tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
        compact = self.compiler.build(graph, backend=backend, schedule=schedule)
        baseline = self.compiler.build(graph, backend=backend, schedule=replace(schedule, workspace_reuse=False))
        plan = compact.metadata['metadata']['workspace_plan']
        check_plan(self, plan)
        path = self.root / f'bundle-{graph.name}-{backend}-{engine}'
        export_bundle(compact, path)
        loaded = OperatorBundle(path).load()
        guarded = np.full(loaded.workspace_bytes + 128, 0xA5, 'u1')
        originals = {name: value.copy() for name, value in arrays.items()}
        output_guards = [np.full(ref.size + 32, 37, ref.dtype) for ref in expected]
        outputs = tuple(backing[16:-16].reshape(ref.shape) for backing, ref in zip(output_guards, expected))
        prepared = loaded.prepare(workspace=guarded[64:-64], outputs=outputs, **arrays)
        for _ in range(2):
            for actual, ref in zip(prepared(), expected): np.testing.assert_array_equal(actual, ref)
            for actual, ref in zip(baseline(**arrays), expected): np.testing.assert_array_equal(actual, ref)
            for backing in output_guards:
                np.testing.assert_array_equal(backing[:16], 37)
                np.testing.assert_array_equal(backing[-16:], 37)
            np.testing.assert_array_equal(guarded[:64], 0xA5)
            np.testing.assert_array_equal(guarded[-64:], 0xA5)
        for name in arrays: np.testing.assert_array_equal(arrays[name], originals[name])
        report = dict(status='passed', kernel=graph.name, backend=backend, engine=engine,
            category=category, baseline_bytes=baseline.workspace_bytes, reused_bytes=compact.workspace_bytes,
            baseline_sha256=baseline.metadata['library_sha256'], library_sha256=compact.metadata['library_sha256'],
            plan=plan, cases=2, bundle=path.name, guards=128, output_guards=32, inputs_unchanged=True)
        (self.root / f'{graph.name}-{backend}-{engine}.json').write_text(json.dumps(report))

    def test_typed_scans_and_empty_outputs(self):
        from aks import bfloat16_dtype
        for dtype, storage in [('i8', 'i1'), ('u8', 'u1'), ('i32', 'i4'), ('f16', 'f2'),
                               ('bf16', bfloat16_dtype()), ('f32', 'f4'), ('f64', 'f8')]:
            values = (np.arange(3 * 38).reshape(3, 38) % 7).astype(storage)[:, ::-2]
            x = input_tensor('x', values.shape, dtype)
            graph = Kernel('reuse_typed_' + dtype, x.cumsum(1).cumsum(0).cumsum(1))
            wide = values.astype('i4' if dtype in ('i8', 'u8', 'i32') else ('f8' if dtype == 'f64' else 'f4'))
            expected = np.cumsum(np.cumsum(np.cumsum(wide, axis=1, dtype=wide.dtype), axis=0,
                                           dtype=wide.dtype), axis=1, dtype=wide.dtype)
            for backend in ('llvm', 'c'):
                for engine in (('scalar',) if dtype == 'f64' else ('scalar', 'sve')):
                    self.check_case(graph, dict(x=values), (expected,), backend, engine, 'typed')
        for shape in ((0, 19), (3, 0)):
            graph = Kernel('reuse_empty_' + str(shape[0]), reuse_chain.trace(input_tensor('x', shape)).outputs)
            for backend in ('llvm', 'c'):
                for engine in ('scalar', 'sve'):
                    self.check_case(graph, dict(x=np.empty(shape, 'f4')), (np.empty(shape, 'f4'),), backend, engine, 'empty')

    def test_scatter_gather_partial_updates(self):
        x, index = input_tensor('x', (19,)), input_tensor('index', (9,), 'i32')
        first = x.cumsum(0)
        updated = first.scatter(index, first.gather(index, other=0), reduction='add')
        graph = Kernel('reuse_indexed', (updated.cumsum(0), first))
        values = np.arange(19, dtype='f4')[::-1]
        indexes = np.array([3, 0, 3, -1, 18, 19, 7, 3, 1], 'i4')
        prefix = np.cumsum(values)
        expected = prefix.copy()
        for pos in indexes:
            if 0 <= pos < 19: expected[pos] += prefix[pos]
        for backend in ('llvm', 'c'):
            for engine in ('scalar', 'sve'):
                self.check_case(graph, dict(x=values, index=indexes), (np.cumsum(expected), prefix),
                                backend, engine, 'indexed')

    def test_pinned_sme_workspace(self):
        for dtype, storage in (('f32', 'f4'), ('i8', 'i1'), ('f16', 'f2')):
            left = (np.arange(17 * 19).reshape(17, 19) % 5).astype(storage)
            right = (np.arange(19 * 33).reshape(19, 33) % 7).astype(storage)
            graph = Kernel('reuse_sme_' + dtype, input_tensor('a', left.shape, dtype) @ input_tensor('b', right.shape, dtype))
            wide = 'i4' if dtype == 'i8' else 'f4'
            expected = left.astype(wide) @ right.astype(wide)
            for backend in ('llvm', 'c'):
                self.check_case(graph, dict(a=left, b=right), (expected,), backend, 'sme', 'pinned')

    def test_nested_simultaneous_states(self):
        values = (np.arange(57, dtype='f4').reshape(3, 19) % 9)[:, ::-1]
        for count in (0, 2):
            traced = reuse_states.trace(input_tensor('x', values.shape), input_tensor('count', (), 'i32'))
            graph = Kernel('reuse_states_' + str(count), traced.outputs)
            left, right = values.copy(), values * .25
            for _ in range(count):
                for _ in range(2): left, right = np.cumsum(right, axis=1) * .125, np.cumsum(left, axis=1) * .25
            steps = 0
            while np.max(np.abs(left)) > 1 and steps < 16:
                left, right = right * .5, left * .25
                steps += 1
            for backend in ('llvm', 'c'):
                for engine in ('scalar', 'sve'):
                    self.check_case(graph, dict(x=values, count=np.array(count, 'i4')),
                                    (left, right, np.array(steps, 'i4')), backend, engine, 'states')

    def test_parallel_children_and_relocated_bundle(self):
        from aks import CpuTopology, OperatorBundle, export_bundle
        from aks.pool import NativePool
        values = (np.arange(9 * 19, dtype='f4').reshape(9, 19) % 11)[:, ::-1]
        graph = reuse_chain.trace(input_tensor('x', values.shape))
        with NativePool(2, cpus=CpuTopology.host().select(2, policy='compact'), compiler=self.compiler) as pool:
            for backend in ('llvm', 'c'):
                for engine in ('scalar', 'sve'):
                    schedule = Schedule(threads=2, task_rows=4, matrix_engine=engine, workspace_reuse=True,
                                        tile=(1, 16, 1) if engine == 'sve' else (16, 32, 32))
                    compact = self.compiler.build(graph, backend=backend, schedule=schedule, pool=pool)
                    baseline = self.compiler.build(graph, backend=backend,
                        schedule=replace(schedule, workspace_reuse=False), pool=pool)
                    self.assertLess(compact.workspace_bytes, baseline.workspace_bytes)
                    path = self.root / f'parallel-bundle-{backend}-{engine}'
                    export_bundle(compact, path)
                    loaded = OperatorBundle(path).load(pool=pool)
                    guarded = np.full(loaded.workspace_bytes + 128, 0xA5, 'u1')
                    call = loaded.prepare_launch(x=values, workspace=guarded[64:-64])
                    for sign in (1, -1):
                        values *= sign
                        expected = chain_reference(values)[1]
                        np.testing.assert_array_equal(call()[0], expected)
                        np.testing.assert_array_equal(baseline(x=values)[0], expected)
                        np.testing.assert_array_equal(guarded[:64], 0xA5)
                        np.testing.assert_array_equal(guarded[-64:], 0xA5)
                    children = []
                    for before, after in zip(baseline.children, compact.children):
                        plan = after.metadata['metadata']['workspace_plan']
                        check_plan(self, plan)
                        children.append(dict(kernel=after.kernel.name, plan=plan,
                            baseline_sha256=before.metadata['library_sha256'], library_sha256=after.metadata['library_sha256']))
                    report = dict(status='passed', category='parallel', backend=backend, engine=engine,
                        children=children, baseline_bytes=baseline.workspace_bytes, reused_bytes=compact.workspace_bytes,
                        cases=2, guards=128, bundle=path.name)
                    (self.root / f'parallel-{backend}-{engine}.json').write_text(json.dumps(report))

    def test_chains_regions_strides_guards_and_aot(self):
        from aks import OperatorBundle, export_bundle
        x = input_tensor('x', (3, 19))
        values = (np.arange(-28, 29, dtype='f4') / 64).reshape(3, 19)[:, ::-1]
        graphs = [reuse_chain.trace(x), reuse_shared.trace(x),
                  reuse_regions.trace(x, input_tensor('count', (), 'i32'), input_tensor('flag', (), 'bool'))]
        for backend in ('llvm', 'c'):
            for engine in ('scalar', 'sve'):
                schedule = Schedule() if engine == 'scalar' else Schedule(matrix_engine='sve', tile=(1, 16, 1))
                for graph in graphs:
                    with self.subTest(backend=backend, engine=engine, kernel=graph.name):
                        baseline = self.compiler.build(graph, backend=backend, schedule=schedule)
                        compact = self.compiler.build(graph, backend=backend, schedule=replace(schedule, workspace_reuse=True))
                        plan = compact.metadata['metadata']['workspace_plan']
                        check_plan(self, plan)
                        if graph.name == 'reuse_chain': self.assertLess(compact.workspace_bytes, baseline.workspace_bytes)
                        path = self.root / f'bundle-{graph.name}-{backend}-{engine}'
                        export_bundle(compact, path)
                        loaded = OperatorBundle(path).load()
                        guarded = np.full(loaded.workspace_bytes + 128, 0xA5, 'u1')
                        inputs = dict(x=values)
                        if graph.name == 'reuse_regions': inputs.update(count=np.array(0, 'i4'), flag=np.array(False))
                        prepared = loaded.prepare(workspace=guarded[64:-64], **inputs)
                        cases = [(0, False), (2, True), (3, False), (-1, True)] if graph.name == 'reuse_regions' else [(0, False)]
                        for count, flag in cases:
                            if graph.name == 'reuse_regions':
                                inputs['count'][...], inputs['flag'][...] = count, flag
                                expected = regions_reference(values, count, flag)
                            else:
                                first, last = chain_reference(values)
                                expected = (last,) if graph.name == 'reuse_chain' else (first, last)
                            for actual, reference in zip(prepared(), expected): np.testing.assert_array_equal(actual, reference)
                            for actual, reference in zip(baseline(**inputs), expected): np.testing.assert_array_equal(actual, reference)
                            np.testing.assert_array_equal(guarded[:64], 0xA5)
                            np.testing.assert_array_equal(guarded[-64:], 0xA5)
                        report = dict(status='passed', kernel=graph.name, backend=backend, engine=engine,
                                      baseline_bytes=baseline.workspace_bytes, reused_bytes=compact.workspace_bytes,
                                      baseline_sha256=baseline.metadata['library_sha256'],
                                      library_sha256=compact.metadata['library_sha256'], plan=plan,
                                      cases=cases, bundle=path.name, guards=128)
                        (self.root / f'{graph.name}-{backend}-{engine}.json').write_text(json.dumps(report))


if __name__ == '__main__': unittest.main()
