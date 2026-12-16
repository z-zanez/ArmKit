"""Read-only reduction pipelining preserves coordinates and recurrence order."""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.lowering import Instruction, Lowerer, Value


@contextmanager
def candidate():
    from aks.loop_bounds import tighten_loop_bounds
    from register_pipeline_candidate import pipeline_readonly_reductions
    def lower(lowerer, body, setup=()):
        return pipeline_readonly_reductions(lowerer, tighten_loop_bounds(lowerer, body, setup))
    with patch('aks.loop_bounds.tighten_loop_bounds', side_effect=lower):
        yield


def instructions(body):
    for ins in body:
        yield ins
        yield from instructions(ins.body)


def graph(kind, length=129):
    dtype = 'i8' if kind == 'byte' else 'i32' if kind in ('integer', 'coupled') else 'f32'
    shape = (2, length, 19) if kind in ('volume', 'expression', 'nonlinear') else (3, length)
    x = input_tensor('x', shape, dtype)
    source = x * x + .125 if kind in ('expression', 'nonlinear') else x
    if kind == 'nonlinear': source = source.exp()
    if kind == 'pointwise': outputs = (x + 1, x * 2)
    elif kind == 'coupled': outputs = ((source * 3 + 7).sum(1), (source * 3 + 7).max(1))
    else: outputs = (source.sum(1), source.max(1), source.min(1))
    return Kernel('register_pipeline_' + kind, outputs)


def values(kernel, order='C'):
    node = kernel.inputs[0]
    data = np.linspace(-.25, .25, np.prod(node.shape)).reshape(node.shape)
    if not node.dtype.floating: data = (np.arange(np.prod(node.shape)).reshape(node.shape) % 67) - 33
    data = np.array(data, dtype=node.dtype.numpy_name, order='F' if order == 'F' else 'C')
    return data[..., ::-1] if order == 'negative' else data


def recurrence(length, grouped=False):
    lowerer = Lowerer(Kernel('pipeline_trace', input_tensor('x', (1,))), Schedule())
    iv, acc, result = (lowerer.value('i64') for _ in range(3))
    inner = []
    address = lowerer.emit(inner, 'mul', 'i64', iv, lowerer.const(inner, 2))
    value = lowerer.emit(inner, 'load', 'i64', address, input=0)
    first = lowerer.emit(inner, 'sub', 'i64', value, acc)
    if grouped:
        acc2, result2 = lowerer.value('i64'), lowerer.value('i64')
        second = lowerer.emit(inner, 'add', 'i64', acc, acc2)
        loop = Instruction('reduce_group', args=(first, second), attrs={
            'iv': iv, 'extent': length, 'accs': (acc, acc2), 'results': (result, result2),
            'initials': (4, 7)}, body=inner)
        return lowerer, loop, (result, result2)
    return lowerer, Instruction('reduce', result, (first,),
        attrs={'iv': iv, 'acc': acc, 'extent': length, 'initial': 4}, body=inner), (result,)


def interpret(block, data):
    state, reads, updates = {}, [], []
    def resolve(value): return state[value] if isinstance(value, Value) else value
    def walk(items):
        for ins in items:
            if ins.op in ('reduce', 'reduce_group'):
                accs = (ins.attrs['acc'],) if ins.op == 'reduce' else ins.attrs['accs']
                results = (ins.result,) if ins.op == 'reduce' else ins.attrs['results']
                initial = (ins.attrs.get('initial', 0),) if ins.op == 'reduce' else ins.attrs.get('initials', (0,) * len(accs))
                current = tuple(map(resolve, initial))
                for index in range(ins.attrs['extent']):
                    state.update(zip(accs, current))
                    state[ins.attrs['iv']] = index
                    walk(ins.body)
                    current = tuple(map(resolve, ins.args))
                state.update(zip(results, current))
                continue
            args = tuple(map(resolve, ins.args))
            if ins.op == 'constant': result = ins.attrs['value']
            elif ins.op == 'load':
                reads.append(args[0])
                result = data[args[0]]
            elif ins.op == 'mul': result = args[0] * args[1]
            elif ins.op == 'sub':
                result = args[0] - args[1]
                updates.append(result)
            elif ins.op == 'add': result = args[0] + args[1]
            else: raise AssertionError(ins.op)
            state[ins.result] = result
    walk(block)
    return state, reads, updates


class RegisterPipelineTests(unittest.TestCase):
    def test_exact_reads_and_simultaneous_recurrence_updates(self):
        from register_pipeline_candidate import pipeline_readonly_reductions
        for length in (0, 1, 2, 3, 4, 7, 16, 17, 129):
            for grouped in (False, True):
                lowerer, loop, outputs = recurrence(length, grouped)
                original = deepcopy(loop)
                new = pipeline_readonly_reductions(lowerer, [loop])
                data = np.arange(max(1, length * 2)) * 13 - 7
                old_state, old_reads, old_updates = interpret([loop], data)
                state, reads, updates = interpret(new, data)
                self.assertEqual([state[v] for v in outputs], [old_state[v] for v in outputs])
                self.assertEqual(reads, old_reads)
                self.assertEqual(updates, old_updates)
                self.assertEqual(loop, original)
                self.assertEqual(pipeline_readonly_reductions(lowerer, new), new)
                self.assertEqual(new == [loop], length < 2)

    def test_state_dependent_addresses_effects_and_dynamic_trips_are_unchanged(self):
        from register_pipeline_candidate import reduction_stages
        _, loop, _ = recurrence(7)
        self.assertIsNotNone(reduction_stages(loop))
        for op in ('workspace_store', 'assertion', 'arm_za_zero', 'unknown', 'atomic_load'):
            changed = deepcopy(loop)
            changed.body.append(Instruction(op, Value('effect', 'i64')))
            self.assertIsNone(reduction_stages(changed))
        changed = deepcopy(loop)
        changed.body[1].args = (changed.attrs['acc'], changed.body[1].args[1])
        self.assertIsNone(reduction_stages(changed))
        for extent in (True, -1, Value('dynamic', 'i64'), 2**63):
            self.assertIsNone(reduction_stages(replace(loop, attrs={**loop.attrs, 'extent': extent})))
        changed = deepcopy(loop)
        changed.body[1].attrs['hidden'] = loop.attrs['acc']
        self.assertIsNone(reduction_stages(changed))

    def test_reductions_with_nested_or_invalid_ssa_are_not_speculated(self):
        from register_pipeline_candidate import reduction_stages
        _, loop, _ = recurrence(7)
        changed = deepcopy(loop)
        changed.body[2].body = [Instruction('load', Value('inner', 'i64'))]
        self.assertIsNone(reduction_stages(changed))
        changed = deepcopy(loop)
        changed.body[0].attrs['dependency'] = changed.body[-1].result
        self.assertIsNone(reduction_stages(changed))
        changed = deepcopy(loop)
        changed.body[1].result = changed.body[0].result
        self.assertIsNone(reduction_stages(changed))

    def test_initial_states_and_bindings_are_well_formed(self):
        from register_pipeline_candidate import reduction_stages
        _, loop, _ = recurrence(7, grouped=True)
        for initials in ((), (1,), (1, 2, 3), None, (loop.attrs['iv'], 0),
                         (loop.args[0], 0), (Value('wrong_type', 'f32'), 0)):
            self.assertIsNone(reduction_stages(replace(loop, attrs={**loop.attrs, 'initials': initials})))
        self.assertIsNotNone(reduction_stages(replace(loop, attrs={
            **loop.attrs, 'initials': (Value('external', 'i64'), 7)})))
        for field in ('accs', 'results'):
            self.assertIsNone(reduction_stages(replace(loop, attrs={
                **loop.attrs, field: (loop.attrs[field][0],) * 2})))
        self.assertIsNone(reduction_stages(replace(loop, args=(1, loop.args[1]))))

    def test_actual_lowerings_emit_valid_both_backends_and_keep_workspace(self):
        from aks.arm import lower_sve
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
        from llvmlite import binding
        for bits in (128, 512):
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=bits)
            schedule = Schedule(matrix_engine='sve', tile=(1, bits // 16, 1), workspace_reuse=True)
            for kind in ('integer', 'byte', 'coupled', 'volume', 'expression', 'nonlinear', 'pointwise'):
                kernel = graph(kind, 35)
                old = lower_sve(kernel, schedule, target)
                with candidate(): new = lower_sve(kernel, schedule, target)
                self.assertEqual(new.workspace_bytes, old.workspace_bytes)
                self.assertEqual(new.setup, old.setup)
                self.assertEqual(new.preparations, old.preparations)
                piped = [i for i in instructions(new.body) if i.attrs.get('register_pipeline')]
                if kind in ('integer', 'byte', 'coupled', 'volume', 'expression'):
                    self.assertTrue(piped, (bits, kind))
                if kind == 'pointwise': self.assertEqual(old, new)
                binding.parse_assembly(VectorLLVMEmitter().emit(new)).verify()
                self.assertIn('aks_kernel', VectorCEmitter().emit(new))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled Arm execution required')
class NativeRegisterPipelineTests(unittest.TestCase):
    def test_recurrence_order_tail_guards_and_exports(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        backend = os.environ['AKS_LAYOUT_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'register-pipeline'
        root.mkdir(parents=True, exist_ok=False)
        compiler, records = Compiler(cache_dir=root / 'cache'), []
        schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided', workspace_reuse=True)
        for kind in ('integer', 'byte', 'coupled', 'volume', 'expression', 'nonlinear', 'pointwise'):
            for length in (0, 1, 17, 35, 129):
                kernel = graph(kind, length)
                exes = []
                for enabled in (False, True):
                    with candidate() if enabled else nullcontext():
                        exes.append(compiler.build(kernel, backend=backend, schedule=schedule))
                for layout in ('C', 'F', 'negative'):
                    array = values(kernel, layout)
                    guards = [[guarded_empty(n.shape, n.dtype.numpy_name) for n in kernel.outputs] for _ in exes]
                    workspaces = [guarded_empty((e.workspace_bytes,), 'u1') for e in exes]
                    calls = [e.native(compiler).prepare(x=array, outputs=tuple(g.array for g in outputs), workspace=w.array)
                             for e, outputs, w in zip(exes, guards, workspaces)]
                    for _ in range(2):
                        if array.size: array[...] = -array
                        actual = [tuple(v.copy() for v in call()) for call in calls]
                        expected = kernel.interpret(x=array)
                        for old, new, reference in zip(*actual, expected):
                            np.testing.assert_array_equal(new, old)
                            np.testing.assert_allclose(new, reference, rtol=3e-5, atol=3e-5)
                        for guard in (*guards[0], *guards[1], *workspaces): guard.check()
                    if length == 35 and layout == 'F':
                        path = root / ('export-' + kind)
                        export_bundle(exes[1], path)
                        with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('deployment compiled')):
                            loaded = OperatorBundle(path).load()
                        for got, expected in zip(loaded(x=array), calls[0]()):
                            np.testing.assert_array_equal(got, expected)
                    records.append(dict(kind=kind, length=length, layout=layout, status='passed',
                        binaries=[dict(path=str(e.library), sha256=e.metadata['library_sha256']) for e in exes],
                        workspace_bytes=[e.workspace_bytes for e in exes]))
                    (root / 'partial.json').write_text(json.dumps(records, indent=2) + '\n')
        (root / 'report.json').write_text(json.dumps(dict(status='passed', records=records), indent=2) + '\n')


if __name__ == '__main__': unittest.main()
