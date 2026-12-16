"""All-use closure and per-producer work bounds for shared affine demands."""
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, select
from aks.shared_demand import propagate_shared_slices
from aks.transforms import common_subexpressions
from shared_demand_candidate import candidate


def fixture(kind, shape):
    m, k, n = shape
    x = input_tensor('x', (2*m+1, 2*k+1))
    bias = input_tensor('bias', (2*k+1,))
    value = (x + bias) * (x + .125)
    if kind == 'nonlinear': value = (value*.25).tanh()
    dtype = {'half':'f16', 'bfloat':'bf16', 'integer':'i8'}.get(kind, 'f32')
    if dtype != 'f32':
        value = ((value*8).cast(dtype, rounding='nearest_even', saturate=True)
                 if dtype == 'i8' else value.cast(dtype))
    left, right = value[:m, 1::2], value[m+1:, 1::2]
    if kind == 'reverse': right = right[::-1, ::-1]
    if kind == 'reduction':
        outputs = (left.sum(1), right.max(1))
    elif kind in ('matrix', 'half', 'bfloat', 'integer'):
        b, c = input_tensor('b', (k, n), dtype), input_tensor('c', (k, n), dtype)
        outputs = (left @ b, right @ c)
    else:
        outputs = (left + .25, right - .25)
    return Kernel('shared_demand_'+kind, outputs)


def build(graph, compiler, pool, backend, *, optimized):
    from contextlib import nullcontext
    from aks import plan_composition
    from test_layout_transforms import matrix_schedule
    with candidate() if optimized else nullcontext():
        plan = plan_composition(graph, compiler=compiler, target=pool.target, backend=backend, workers=2,
            matrix_schedule=matrix_schedule(graph),
            vector_schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided'))
        return plan, plan.build(compiler, pool=pool)


def check_outputs(kind, arrays, old, new):
    if kind != 'nonlinear':
        for a, b in zip(old, new):
            np.testing.assert_array_equal(a, b)
        return
    # The scalar libm and SVE polynomial paths are not bitwise equivalent.
    # Propagate the existing four-ULP tanh criterion through the FP32 epilogue,
    # including cancellation, instead of applying a blanket output tolerance.
    x, bias = arrays['x'], arrays['bias']
    argument = ((x + bias) * (x + np.float32(.125))) * np.float32(.25)
    rounded = np.tanh(argument.astype('f8')).astype('f4')
    lower, upper = rounded.copy(), rounded.copy()
    for _ in range(4):
        lower = np.nextafter(lower, np.float32(-np.inf))
        upper = np.nextafter(upper, np.float32(np.inf))
    m = (x.shape[0] - 1) // 2
    slices = ((slice(None, m), slice(1, None, 2)), (slice(m+1, None), slice(1, None, 2)))
    for outputs in (old, new):
        for actual, key, offset in zip(outputs, slices, (.25, -.25)):
            lo, hi = lower[key] + np.float32(offset), upper[key] + np.float32(offset)
            if not np.all((actual >= lo) & (actual <= hi)):
                raise AssertionError('nonlinear output exceeds propagated four-ULP tanh envelope')


class SharedDemandTests(unittest.TestCase):
    def test_nonlinear_envelope_rejects_excess_error(self):
        graph = fixture('nonlinear', (3, 7, 5))
        arrays = {'x':np.full((7, 15), .25, 'f4'), 'bias':np.zeros(15, 'f4')}
        expected = graph.interpret(**arrays)
        check_outputs('nonlinear', arrays, expected, expected)
        wrong = tuple(value.copy() for value in expected)
        wrong[0][0, 0] += np.float32(1e-5)
        with self.assertRaisesRegex(AssertionError, 'four-ULP'):
            check_outputs('nonlinear', arrays, expected, wrong)
        with self.assertRaises(AssertionError):
            check_outputs('plain', arrays, expected, wrong)

    def check(self, graph, arrays):
        before = graph.to_json()
        with candidate():
            result = common_subexpressions(graph)
            with np.errstate(all='ignore'):
                for a, b in zip(graph.interpret(**arrays), result.interpret(**arrays)):
                    np.testing.assert_array_equal(np.ascontiguousarray(a).view('u1'),
                                                  np.ascontiguousarray(b).view('u1'))
            self.assertIs(common_subexpressions(result), result)
        self.assertEqual(graph.to_json(), before)
        self.assertEqual(Kernel.from_json(result.to_json()).to_json(), result.to_json())
        return result

    def test_multiple_consumers_share_one_closed_work_proof(self):
        x = input_tensor('x', (9, 13))
        value = (x + .125) * (x - .25)
        graph = Kernel('split', (value[:4], value[5:]))
        old = common_subexpressions(graph)
        self.assertIn(value, old.nodes)
        result = self.check(graph, {'x':np.arange(117, dtype='f4').reshape(9, 13)/128})
        self.assertNotIn(value, result.nodes)
        self.assertEqual(sum(np.prod(n.shape) for n in result.nodes if n.op == 'mul'), 8*13)

    def test_public_unconverted_and_expanding_uses_stay(self):
        x = input_tensor('x', (9, 13))
        value = (x + .125) * .5
        for outputs in ((value, value[:4], value[5:]),
                        (value[:4], value[5:], value.sum(0)),
                        (value[:8], value[1:]),
                        (value[:4], value[5:], (value+1).reshape(13, 9))):
            graph = Kernel('boundary', outputs)
            self.assertIs(propagate_shared_slices(graph), graph)

    def test_rejection_propagates_across_producer_dependencies(self):
        x = input_tensor('x', (9, 13))
        shared = x + .125
        a, b = shared*.5, shared-.25
        graph = Kernel('closure', (a[:4], a[5:], b[:4], b[5:], b.sum(0)))
        self.assertIs(propagate_shared_slices(graph), graph)

    def test_broadcast_work_is_counted_at_the_producer_shape(self):
        x, bias = input_tensor('x', (8, 13)), input_tensor('bias', (13,))
        prepared = bias*.5
        value = x + prepared
        graph = Kernel('broadcast', (value[:4], value[4:]))
        result = self.check(graph, {'x':np.ones(x.shape, 'f4'), 'bias':np.arange(13, dtype='f4')})
        self.assertEqual(sum(np.prod(n.shape) for n in result.nodes if n.op == 'mul'), 13)

    def test_signed_empty_fixed_axes_and_explicit_casts(self):
        x = input_tensor('x', (5, 7, 9))
        values = np.resize(np.array([0., -0., np.nan, np.inf, -np.inf, .3333, 1.0004], 'f4'), x.shape)
        for dtype in ('f32', 'f16', 'bf16', 'i8'):
            value = x.cast(dtype, rounding='nearest_even', saturate=True) if dtype == 'i8' else x.cast(dtype)
            value = value.cast('f32') + .125
            arrays = {'x':np.nan_to_num(values, nan=0., posinf=2., neginf=-2.) if dtype == 'i8' else values}
            for outputs in ((value[::2, :, ::3], value[1::2, :, ::3]),
                            (value[:2, ::-1], value[3:, ::-1]),
                            (value[0, None, :, :], value[-1, None, :, :]),
                            (value[:0], value[1:2])):
                self.check(Kernel('typed', outputs), arrays)

    def test_effects_reductions_symbolic_and_retained_frontiers(self):
        from aks.assertions import after
        x = input_tensor('x', (9, 13))
        for value in (after(input_tensor('token', (), 'i32'), x+.5),
                      (x+.5).sum(1), (x+.5).reshape(13, 9)):
            graph = Kernel('boundary', (value[:2], value[3:]))
            self.assertIs(propagate_shared_slices(graph), graph)
        symbolic = input_tensor('x', ('M', 'N'))+.5
        graph = Kernel('symbolic', (symbolic[:2], symbolic[3:]))
        self.assertIs(propagate_shared_slices(graph), graph)

    def test_independent_valid_component_survives_invalid_component(self):
        x, y = input_tensor('x', (9, 13)), input_tensor('y', (9, 13))
        a, b = x+.125, y-.25
        graph = Kernel('independent', (a[:4], a[5:], b[:8], b[1:]))
        result = self.check(graph, {'x':np.ones(x.shape, 'f4'), 'y':np.zeros(y.shape, 'f4')})
        self.assertNotIn(a, result.nodes)
        self.assertIn(b, result.nodes)

    def test_random_non_named_compositions(self):
        rng = np.random.default_rng(6241)
        for _ in range(100):
            x = input_tensor('x', (9, 13))
            value = x
            for _ in range(4):
                op = int(rng.integers(4))
                if op == 0: value = (value+.125)*.5
                elif op == 1: value = value.cast('f16').cast('f32')
                elif op == 2: value = select(value > 0, value*.5, value-.125)
                else: value = value.abs()
            graph = Kernel('random', (value[:4, ::-2], value[5:, ::-2]))
            self.check(graph, {'x':rng.uniform(-.5, .5, x.shape).astype('f4')})

    def test_emitters_and_composition_stage_consumers(self):
        from aks import plan_composition
        from test_auto_schedule import TARGET, offline_compiler
        from test_layout_transforms import matrix_schedule
        from llvmlite import binding
        for kind in ('plain', 'nonlinear', 'reverse', 'reduction', 'matrix', 'half', 'bfloat', 'integer'):
            graph = fixture(kind, (5, 37, 19))
            for backend in ('c', 'llvm'):
                compiler = offline_compiler()
                with candidate():
                    plan = plan_composition(graph, compiler=compiler, target=TARGET, backend=backend, workers=2,
                        matrix_schedule=matrix_schedule(graph),
                        vector_schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided'))
                    for stage in plan.stages:
                        source = compiler._source(stage.kernel, backend, stage.schedule, TARGET)[0]
                        if backend == 'llvm': binding.parse_assembly(source).verify()


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled Arm execution required')
class NativeSharedDemandTests(unittest.TestCase):
    def test_typed_consumers_replay_guards_and_exports(self):
        from aks import export_program, ProgramBundle
        from aks.runtime import Compiler
        from aks.pool import NativePool
        from aks.testing import guarded_empty
        from test_layout_transforms import arrays_for
        from test_sve_reduction_expression import exact_equal
        compiler, backend = Compiler(), os.environ['AKS_LAYOUT_BACKEND']
        rng, records = np.random.default_rng(8851), []
        with NativePool(2, compiler=compiler, placement='single-numa') as pool, tempfile.TemporaryDirectory() as tmp:
            for kind in ('plain', 'nonlinear', 'reverse', 'reduction', 'matrix', 'half', 'bfloat', 'integer'):
                graph = fixture(kind, (17, 65, 33))
                _, old = build(graph, compiler, pool, backend, optimized=False)
                _, new = build(graph, compiler, pool, backend, optimized=True)
                for layout in ('C', 'F', 'negative'):
                    print('SHARED_DEMAND_NATIVE_CASE', kind, layout, flush=True)
                    arrays = arrays_for(graph, rng, layout)
                    outputs = [guarded_empty(node.shape, node.dtype.numpy_name) for node in graph.outputs]
                    scratch = guarded_empty((new.workspace_bytes,), 'u1')
                    call = new.prepare(**arrays, outputs=tuple(g.array[::-1] for g in outputs),
                        workspace=scratch.array, buffer_checks='native', dispatch='native')
                    reference = old.prepare(**arrays, buffer_checks='native', dispatch='native')
                    for _ in range(3):
                        arrays['x'] *= .5
                        check_outputs(kind, arrays, reference(), call())
                        for guard in (*outputs, scratch): guard.check()
                    records.append(dict(kind=kind, layout=layout, status='passed'))
                for label, exe in (('old', old), ('new', new)):
                    path = Path(tmp)/(kind+'-'+label)
                    values = tuple(np.empty(n.shape, n.dtype.numpy_name) for n in graph.outputs)
                    live = exe.prepare(**arrays, outputs=values)
                    bindings = dict(arrays, **{'out'+str(i):v for i,v in enumerate(values)})
                    export_program(live.graph, path, bindings=bindings)
                    with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('deployment compiled')):
                        with ProgramBundle(path).prepare(bindings, pool=pool) as deployed:
                            deployed()
                            actual = tuple(v.copy() for v in values)
                            for a, e in zip(actual, live()): exact_equal(a, e)
        directory = Path(os.environ['AKS_TEST_ARTIFACTS'])
        directory.mkdir(parents=True, exist_ok=True)
        (directory/'shared-demand-native.json').write_text(json.dumps(dict(status='passed', records=records), indent=2)+'\n')


if __name__ == '__main__': unittest.main()
