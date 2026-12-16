"""Shared descriptor proofs connect typed producers to consumer layouts."""
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, TuningConfig, input_tensor
from aks.composition import ExpressionPartition, _prepare_composition_buffers
from aks.composition_layout import _column_export_candidates, _column_major_candidates
from aks.tuning import _composition_plan
from test_auto_schedule import TARGET, offline_compiler


def fixture(kind='typed', dtype='f16', shape=(19, 35, 17)):
    m, k, n = shape
    x = input_tensor('x', (k, m) if kind == 'transpose' else (m, k))
    if kind == 'chain':
        x = x @ input_tensor('a', (k, k))
    if kind == 'transpose':
        value = (x + .25).T
    elif kind == 'signed':
        value = x[::-1, :] + .25
    elif kind == 'broadcast':
        value = x + input_tensor('bias', (k,))
    else:
        value = x + .25
    value = value.cast(dtype, **({'rounding': 'nearest_even', 'saturate': True} if dtype=='i8' else {}))
    if kind in ('roundtrip', 'chain'):
        value = value.cast('f32')
    b = input_tensor('b', (k, n), value.dtype)
    output = value @ b
    outputs = ((output, value @ input_tensor('c', (k, n+2), value.dtype))
               if kind == 'roundtrip' else (output, value.T.cast('f32').exp()))
    kernel = Kernel('typed_layout_' + kind + '_' + dtype, outputs)
    rng = np.random.default_rng(921)
    values = {}
    for node in kernel.inputs:
        scale = 2 if dtype=='i8' and node.attr('name')=='x' else .1
        data = (rng.normal(0, scale, node.shape) if node.dtype.floating else
                rng.integers(-2, 3, node.shape))
        order = 'C' if node.attr('name')=='x' and kind=='transpose' else 'F'
        values[node.attr('name')] = np.array(data, dtype=node.dtype.numpy_name, order=order)
    if kind=='signed': values['x'] = values['x'][::-1]
    return kernel, values


def base_config(kernel, backend='c'):
    matrices = tuple(i for i, node in enumerate(kernel.nodes) if node.op=='matmul')
    mode = 'sme-standard' if any(node.op=='matmul' and node.args[0].dtype.value=='bf16'
                                for node in kernel.nodes) else 'strict'
    return TuningConfig(Schedule(matrix_engine='sme', tile=(16, 32, 32), bf16_mode=mode), backend,
        ExpressionPartition(Schedule(matrix_engine='sve', tile=(1, 32, 1), workspace_reuse=True),
                            materialize=matrices))


def choices(kernel, values, compiler, pool, target, backend='c'):
    original = base_config(kernel, backend)
    plan = _composition_plan(original, compiler, kernel, target, pool)
    layouts = _column_export_candidates(plan, values, compiler=compiler, alternatives=True)
    return original, tuple(replace(original, partition=replace(original.partition, column_major=layout))
                           for layout in layouts)


class TypedLayoutPropagationTests(unittest.TestCase):
    def test_automatic_discovery_preserves_originals_without_new_options(self):
        from aks import plan_schedules
        from aks.auto_schedule import _composition_alternatives
        compiler, pool = offline_compiler(), SimpleNamespace(cpus=(0, 1))
        for dtype in ('f16', 'bf16', 'i8'):
            kernel, values = fixture(dtype=dtype)
            original = plan_schedules(kernel, compiler=compiler, target=TARGET, backend='c',
                threads=2, bf16_mode='sme-standard' if dtype=='bf16' else 'strict')
            with patch('subprocess.run', side_effect=AssertionError('discovery compiled')):
                found = _composition_alternatives(original, kernel, compiler, TARGET, pool, values)
            self.assertTrue(set(original.configurations) <= set(found.configurations))
            self.assertTrue(any(c.partition and c.partition.column_major for c in found.configurations))
            self.assertEqual(len(found.configurations), len(set(found.configurations)))
            self.assertEqual(found.report['expression_partitions']['layouts']['max_per_partition'], 2)

    def test_public_intermediates_are_not_rewritten(self):
        compiler, pool = offline_compiler(), SimpleNamespace(cpus=(0, 1))
        kernel, values = fixture()
        plan = _composition_plan(base_config(kernel), compiler, kernel, TARGET, pool)
        node = plan.kernel.nodes[plan.intermediate_ids[0]]
        public = Kernel('public_typed', (*plan.kernel.outputs, node))
        plan = _composition_plan(base_config(public), compiler, public, TARGET, pool)
        self.assertEqual(_column_major_candidates(plan, compiler=compiler), ())

    def test_real_consumers_drive_typed_producers(self):
        compiler, pool = offline_compiler(), SimpleNamespace(cpus=(0, 1))
        for backend in ('c', 'llvm'):
            for dtype in ('f16', 'bf16', 'i8'):
                for kind in ('typed', 'broadcast', 'transpose', 'signed', 'roundtrip', 'chain'):
                    with self.subTest(backend=backend, dtype=dtype, kind=kind):
                        kernel, values = fixture(kind, dtype)
                        with patch('subprocess.run', side_effect=AssertionError('planning compiled')):
                            original, candidates = choices(kernel, values, compiler, pool, TARGET, backend)
                        self.assertTrue(candidates)
                        self.assertLessEqual(len(candidates), 2)
                        for choice in candidates:
                            plan = _composition_plan(choice, compiler, kernel, TARGET, pool)
                            self.assertFalse(set(plan.column_major) & set(plan.output_ids))
                            self.assertEqual(TuningConfig.from_dict(choice.to_dict()), choice)
                        self.assertTrue(any(kernel.nodes[i].op=='cast' for i in candidates[-1].partition.column_major))

    def test_actual_typed_storage_stride_and_bounds(self):
        compiler, pool = offline_compiler(), SimpleNamespace(cpus=(0, 1))
        for dtype in ('f16', 'bf16', 'i8'):
            kernel, values = fixture(dtype=dtype)
            _, candidates = choices(kernel, values, compiler, pool, TARGET)
            plan = _composition_plan(candidates[-1], compiler, kernel, TARGET, pool)
            arrays, destinations, scratch, outputs, storage = _prepare_composition_buffers(plan, values, None, None)
            positions = dict(zip(plan.intermediate_ids, plan.intermediate_layout[0]))
            for node_id in plan.column_major:
                node = plan.kernel.nodes[node_id]
                view = plan.intermediate_view(node_id, positions[node_id])
                size = np.dtype(node.dtype.numpy_name).itemsize
                self.assertEqual(view.strides, (size, node.shape[0]*size))
                actual = next(dest for stage, buffers in zip(plan.stages, destinations)
                              for out, dest in zip(stage.outputs, buffers) if out==node_id)
                self.assertEqual(actual.strides, view.strides)
                self.assertTrue(actual.flags.f_contiguous)
            self.assertTrue(all(output.flags.c_contiguous for output in outputs))

    def test_backward_chain_and_runtime_stride_conflicts(self):
        compiler, pool = offline_compiler(), SimpleNamespace(cpus=(0, 1))
        kernel, values = fixture('chain')
        original = base_config(kernel)
        plan = _composition_plan(original, compiler, kernel, TARGET, pool)
        selected = _column_export_candidates(plan, values, compiler=compiler, alternatives=True)
        self.assertTrue(selected)
        self.assertGreaterEqual(len(selected[-1]), 2)
        for kind in ('typed', 'broadcast', 'signed'):
            kernel, values = fixture(kind)
            original = base_config(kernel)
            plan = _composition_plan(original, compiler, kernel, TARGET, pool)
            values['x'] = np.ascontiguousarray(values['x'])
            self.assertEqual(_column_export_candidates(plan, values, compiler=compiler, alternatives=True), ())


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1', 'scheduled Arm execution required')
class NativeTypedLayoutPropagationTests(unittest.TestCase):
    def test_replay_guards_and_compiler_free_programs(self):
        from aks import ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        from aks.tuning import _build_candidate
        compiler = Compiler()
        backend = os.environ['AKS_LAYOUT_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'typed-layout'
        root.mkdir(parents=True, exist_ok=True)
        records = []
        with NativePool(2, compiler=compiler, placement='single-numa') as pool:
            for dtype in ('f16', 'bf16', 'i8'):
                for kind in ('typed', 'broadcast', 'transpose', 'signed', 'roundtrip', 'chain'):
                    kernel, initial = fixture(kind, dtype)
                    original, candidates = choices(kernel, initial, compiler, pool, pool.target, backend)
                    old = _build_candidate(original, compiler, kernel, pool.target, pool, initial)
                    new = _build_candidate(candidates[-1], compiler, kernel, pool.target, pool, initial)
                    scratch = guarded_empty((new.workspace_bytes,), 'u1')
                    for actual, expected in zip(old.prepare(**initial)(), kernel.interpret(**initial)):
                        np.testing.assert_allclose(actual, expected, rtol=6e-4, atol=6e-5)
                    for order in ('initial', 'C', 'reverse'):
                        values = {name:(value if order=='initial' else np.ascontiguousarray(value)
                                        if order=='C' else value[::-1]) for name, value in initial.items()}
                        expected_call = old.prepare(**values, policy='ready', buffer_checks='native', dispatch='native')
                        call = new.prepare(**values, workspace=scratch.array, policy='ready',
                                           buffer_checks='native', dispatch='native')
                        for _ in range(2):
                            for got, expected in zip(call(), expected_call()):
                                np.testing.assert_allclose(got, expected, rtol=6e-4, atol=6e-5)
                            scratch.check()
                            values['x'][...] *= .5
                        bindings = dict(values, **{'out'+str(i):a for i,a in enumerate(call.outputs)})
                        path = root / (dtype+'-'+kind+'-'+order)
                        export_program(call.graph, path, bindings=bindings)
                        with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('export compiled')):
                            with ProgramBundle(path).prepare(bindings, pool=pool) as restored:
                                restored()
                                for got, expected in zip(call.outputs, expected_call()):
                                    np.testing.assert_allclose(got, expected, rtol=6e-4, atol=6e-5)
                        records.append(dict(dtype=dtype, kind=kind, layout=order,
                            column_major=candidates[-1].partition.column_major,
                            workspace_bytes=new.workspace_bytes, status='passed'))
        (root/'report.json').write_text(json.dumps(dict(status='passed', records=records), indent=2)+'\n')


if __name__=='__main__': unittest.main()
