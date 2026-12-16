"""Affine loop suffix pruning preserves exact effect traces and integer bounds."""
from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch
import os
import json
from pathlib import Path

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.lowering import Instruction, Lowerer, Value
from aks.loop_bounds import tighten_loop_bounds


def old_bounds():
    return patch('aks.loop_bounds.tighten_loop_bounds', side_effect=lambda _,body,setup:body)


def graph(kind, shape):
    x = input_tensor('x', shape)
    shared = getattr(x*.125+1, kind if kind in ('exp', 'log', 'tanh') else 'tanh')()
    outputs = (shared+.125, shared*.5)
    if kind == 'half':
        outputs = (outputs[0].cast('f16'), outputs[1].cast('bf16'))
    if kind == 'multi':
        second = (x*.25+1).exp()
        outputs = (shared+second, shared-second, shared*2)
    return Kernel('loop_bounds_'+kind, outputs)


def fixture(length, width, step, *, shift=0, effect_prefix=False):
    lowerer = Lowerer(Kernel('bounds', input_tensor('x', (1,))), Schedule())
    body, inner, prefix, active = [], [], [], []
    tile, lane = lowerer.value('i64'), lowerer.value('i64')
    start = lowerer.emit(inner, 'mul', 'i64', tile, lowerer.const(inner, width))
    start = lowerer.emit(inner, 'add', 'i64', start, lowerer.const(inner, shift))
    local = lowerer.emit(prefix, 'mul', 'i64', lane, lowerer.const(prefix, step))
    position = lowerer.emit(prefix, 'add', 'i64', start, local)
    valid = lowerer.emit(prefix, 'lt', 'bool', position, lowerer.const(prefix, length))
    if effect_prefix:
        prefix.append(Instruction('effect', args=(position,)))
    active.append(Instruction('effect', args=(position,)))
    prefix.append(Instruction('if', args=(valid,), body=active))
    inner.append(Instruction('for', attrs={'iv':lane, 'extent':width//step}, body=prefix))
    body.append(Instruction('for', attrs={'iv':tile, 'extent':max(1, (length+width-1)//width)}, body=inner))
    return lowerer, body


def execute(block, initial=None):
    values, effects, iterations = dict(initial or {}), [], 0
    def walk(instructions):
        nonlocal iterations
        for ins in instructions:
            args = [values[v] for v in ins.args]
            if ins.op == 'for':
                bound = ins.attrs['extent']
                bound = values[bound] if isinstance(bound, Value) else bound
                for iv in range(max(0, bound)):
                    iterations += 1
                    values[ins.attrs['iv']] = iv
                    walk(ins.body)
            elif ins.op == 'if':
                if args[0]: walk(ins.body)
            elif ins.op == 'effect':
                effects.append(tuple(args))
            else:
                operations = {'add':lambda a,b:a+b, 'sub':lambda a,b:a-b,
                              'mul':lambda a,b:a*b, 'lt':lambda a,b:a<b, 'gt':lambda a,b:a>b,
                              'select':lambda c,a,b:a if c else b,
                              'idiv':lambda a,b:a//b}
                value = ins.attrs['value'] if ins.op == 'constant' else operations[ins.op](*args)
                if ins.result.dtype == 'i64':
                    assert -2**63 <= value < 2**63, (ins, value)
                values[ins.result] = value
    walk(block)
    return effects, iterations


class LoopBoundsTests(unittest.TestCase):
    def test_tail_domains_and_idempotence(self):
        for length in (0, 1, 15, 16, 17, 1023, 1024, 1025, 1039, 1040, 1041, 4097):
            for width, step in ((64, 4), (1024, 16), (960, 48)):
                lowerer, body = fixture(length, width, step)
                snapshot = deepcopy(body)
                new = tighten_loop_bounds(lowerer, body)
                self.assertEqual(execute(body)[0], execute(new)[0])
                self.assertLessEqual(execute(new)[1], execute(body)[1])
                self.assertEqual(body, snapshot)
                self.assertEqual(tighten_loop_bounds(lowerer, new), new)
        lowerer, body = fixture(1025, 1024, 16)
        new = tighten_loop_bounds(lowerer, body)
        self.assertEqual(execute(body)[1], 130)
        self.assertEqual(execute(new)[1], 67)

    def test_random_signed_offsets_and_steps(self):
        rng = np.random.default_rng(318)
        for _ in range(200):
            step = int(rng.integers(1, 65))
            lowerer, body = fixture(int(rng.integers(0, 800)), step*int(rng.integers(1, 33)),
                                    step, shift=int(rng.integers(-200, 200)))
            self.assertEqual(execute(body)[0], execute(tighten_loop_bounds(lowerer, body))[0])

    def test_effectful_prefix_and_unknown_bounds_are_retained(self):
        lowerer, body = fixture(17, 64, 4, effect_prefix=True)
        self.assertEqual(tighten_loop_bounds(lowerer, body), body)
        lowerer, body = fixture(17, 64, 4)
        body[0].attrs['extent'] = Value('dynamic', 'i64')
        self.assertEqual(tighten_loop_bounds(lowerer, body), body)
        body[0].op = 'reduce'
        self.assertEqual(tighten_loop_bounds(lowerer, body), body)

    def test_overflowing_original_prefix_is_not_transformed(self):
        lowerer, body = fixture(17, 64, 4, shift=2**63-1)
        self.assertEqual(tighten_loop_bounds(lowerer, body), body)

    def test_negative_slope_and_unconditional_effect_are_retained(self):
        lowerer, body = fixture(17, 64, 4)
        inner = body[0].body[-1]
        inner.body[-2].args = tuple(reversed(inner.body[-2].args))
        self.assertEqual(tighten_loop_bounds(lowerer, body), body)
        lowerer, body = fixture(17, 64, 4)
        body[0].body[-1].body.append(Instruction('effect', args=()))
        self.assertEqual(tighten_loop_bounds(lowerer, body), body)

    def test_generic_sve_outputs_both_emitters(self):
        from aks.arm import lower_sve
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
        import llvmlite.binding as llvm
        target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
        schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided')
        for kind in ('tanh', 'log', 'exp'):
            x = input_tensor('x', (3, 1025))
            shared = getattr(x, kind)()
            kernel = Kernel('tail_'+kind, (shared+.125, shared*.5))
            with patch('aks.loop_bounds.tighten_loop_bounds', side_effect=lambda _,body,setup:body):
                old = lower_sve(kernel, schedule, target)
            new = lower_sve(kernel, schedule, target)
            self.assertEqual(new.workspace_bytes, old.workspace_bytes)
            self.assertEqual(new.preparations, old.preparations)
            self.assertEqual(new.setup, old.setup)
            # Output grouping may already remove the inactive suffix. The
            # fixtures above independently require and verify actual pruning.
            self.assertIn('for (int64_t', VectorCEmitter().emit(new))
            llvm.parse_assembly(VectorLLVMEmitter().emit(new)).verify()


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled Arm execution required')
class NativeLoopBoundsTests(unittest.TestCase):
    def test_tails_guards_replay_and_exports(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        from contextlib import nullcontext
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'loop-bounds'
        root.mkdir(parents=True)
        backend = os.environ['AKS_LOOP_BOUNDS_BACKEND']
        compiler = Compiler(cache_dir=root/'cache')
        schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided', workspace_reuse=True)
        records = []
        kinds = os.environ.get('AKS_LOOP_BOUNDS_KINDS', 'tanh,log,exp,half,multi').split(',')
        for kind in kinds:
            for shape in ((3, 1025), (2, 3, 1041), (3, 2048)):
                kernel = graph(kind, shape)
                executables = []
                for old in (True, False):
                    with old_bounds() if old else nullcontext():
                        executables.append(compiler.build(kernel, backend=backend, schedule=schedule))
                witness = (compiler.build(Kernel('half_witness', tuple(n.args[0] for n in kernel.outputs)),
                           backend=backend, schedule=schedule) if kind == 'half' else None)
                for layout in ('C', 'F', 'negative'):
                    source = np.linspace(-1, 1, np.prod(shape), dtype='f4').reshape(shape)
                    source = np.asfortranarray(source) if layout == 'F' else source
                    source = source[..., ::-1] if layout == 'negative' else source
                    outputs = [[guarded_empty(n.shape, n.dtype.numpy_name) for n in kernel.outputs]
                               for _ in executables]
                    workspaces = [guarded_empty((e.workspace_bytes,), 'u1') for e in executables]
                    calls = [e.prepare(x=source, outputs=tuple(g.array[..., ::-1] for g in group), workspace=w.array)
                             for e, group, w in zip(executables, outputs, workspaces)]
                    max_float_error, rounding_differences = 0., 0
                    for _ in range(2):
                        source *= -.5
                        actual = [tuple(a.copy() for a in call()) for call in calls]
                        expected = kernel.interpret(x=source)
                        if witness is not None:
                            floating = witness(x=source)
                            reference = witness.kernel.interpret(x=source)
                            for f, r in zip(floating, reference):
                                np.testing.assert_allclose(f, r, rtol=3e-5, atol=1e-6)
                                max_float_error = max(max_float_error, float(np.max(np.abs(f-r))))
                            rounded = tuple(f.astype(n.dtype.numpy_name) for f, n in zip(floating, kernel.outputs))
                            rounding_differences += sum(np.count_nonzero(a != b) for a,b in zip(rounded, expected))
                            for a, b in zip(actual[1], rounded):
                                np.testing.assert_array_equal(a, b)
                        for a, b, reference in zip(*actual, expected):
                            np.testing.assert_array_equal(a, b)
                            if witness is None:
                                np.testing.assert_allclose(b, reference, rtol=3e-5, atol=1e-6)
                        for guard in (*outputs[0], *outputs[1], *workspaces):
                            guard.check()
                    if shape == (3, 1025) and layout == 'F':
                        directory = root/('export-'+kind)
                        export_bundle(executables[1], directory)
                        with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('reload compiled')):
                            restored = OperatorBundle(directory).load()
                        source *= -.5
                        restored_outputs = restored(x=source)
                        for a, b in zip(restored_outputs, calls[0]()):
                            np.testing.assert_array_equal(a, b)
                    records.append(dict(kind=kind, shape=shape, layout=layout, backend=backend,
                        binaries=[dict(path=str(e.library), sha256=e.metadata['library_sha256']) for e in executables],
                        workspace_bytes=[e.workspace_bytes for e in executables],
                        witness=(dict(path=str(witness.library), sha256=witness.metadata['library_sha256'],
                                      max_float_error=max_float_error, rounding_differences=rounding_differences)
                                 if witness else None)))
                    (root/'partial.json').write_text(json.dumps(records, indent=2)+'\n')
        (root/'report.json').write_text(json.dumps(dict(status='passed', records=records), indent=2)+'\n')


if __name__ == '__main__':
    unittest.main()
