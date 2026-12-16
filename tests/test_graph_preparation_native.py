"""Scheduled DAG packing reuse and complete-program timing, not HPCKit parity."""

import json
import os
from pathlib import Path
import statistics
import unittest

import numpy as np

from aks import CpuTopology, Kernel, Schedule, block_scaled_matmul, input_tensor
from aks.native_timing import NativeTimer
from aks.pool import NativePool
from aks.runtime import Compiler


def writer_schedule(target):
    return Schedule(matrix_engine='sve', tile=(1, target.sve_bits//16, 1),
                    threads=2, task_rows=16, output_layout='strided')


def matrices(compiler, pool, dtype, backend, sharing, shape=(17, 19, 33), *, guarded=True):
    m, k, n = shape
    storage = 'i8' if dtype == 'block' else dtype
    rng = np.random.default_rng(318)
    input_dtype = input_tensor('type', (), storage).dtype.numpy_name
    values = []
    for _ in range(2):
        def make(shape):
            data = rng.integers(-4, 5, size=shape) if storage == 'i8' else rng.uniform(-.25, .25, size=shape)
            return data.astype(input_dtype)[..., ::-1]
        values.append(dict(a=make((m, k)), b=make((k, n))))
    if sharing in ('a', 'both'):
        values[1]['a'] = values[0]['a']
    if sharing in ('b', 'both'):
        values[1]['b'] = values[0]['b']
    calls, kernels, guards = [], [], []
    for i, arrays in enumerate(values):
        a, b = input_tensor('a', (m, k), storage), input_tensor('b', (k, n), storage)
        if dtype == 'block':
            sa, sb = input_tensor('sa', ((m+3)//4, (k+7)//8)), input_tensor('sb', ((k+7)//8, (n+7)//8))
            product = block_scaled_matmul(a, b, sa, sb, block=(4, 8, 8))
            arrays.update(sa=np.full(sa.shape, .125+i*.0625, 'f4'), sb=np.full(sb.shape, .25, 'f4'))
        else:
            product = a @ b
            if storage == 'i8':
                product = product.cast('f32')
        kernel = Kernel('dag_branch_'+str(i), product + i*.125)
        schedule = Schedule(matrix_engine='sme', output_layout='strided',
                            bf16_mode='sme-standard' if storage == 'bf16' else 'strict')
        executable = compiler.build(kernel, schedule=schedule, backend=backend, target=pool.target)
        backing = np.full((m, n*2 if guarded else n), 1234, 'f4')
        output = backing[:, ::2][:, ::-1] if guarded else backing
        calls.append(executable.prepare(**arrays, outputs=(output,)))
        kernels.append(kernel)
        guards.append(backing)
    graph = pool.prepare_graph(calls, policy='ready', buffer_checks='native', dispatch='native')
    return graph, kernels, values, guards


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeGraphPreparationTests(unittest.TestCase):
    def test_both_backends_types_sharing_guards_and_replays(self):
        compiler, records = Compiler(), []
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'graph-preparation'
        root.mkdir(parents=True, exist_ok=True)
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for backend in ('llvm', 'c'):
                for dtype in ('f32', 'f16', 'bf16', 'i8', 'block'):
                    for sharing in ('a', 'b', 'both'):
                        original, kernels, values, guards = matrices(compiler, pool, dtype, backend, sharing)
                        plan = original.inspect_preparations()
                        self.assertGreater(plan.saved_preparation_executions, 0)
                        old_bytes = sum((g.size+63)//64*64 for g in plan._layout.groups)
                        old_bytes += sum((c.workspace.nbytes+63)//64*64
                                         for c in original.original_calls)
                        self.assertLess(plan.workspace_bytes, old_bytes)
                        from aks.testing import guarded_empty
                        scratch = guarded_empty((plan.workspace_bytes,), 'u1')
                        optimized = plan.prepare(workspace=scratch.array,
                                                 buffer_checks='native', dispatch='native')
                        for replay in range(3):
                            arrays = tuple({id(a): a for v in values for a in v.values()}.values())
                            if replay:
                                for a in arrays:
                                    a[...] = -a if a.dtype == np.dtype('i1') else a*.75
                            before = [a.copy() for a in arrays]
                            expected = [k.interpret(**v) for k, v in zip(kernels, values)]
                            optimized.preparation_workspace.fill(0xA5)
                            actual = optimized()
                            scratch.check()
                            self.assertIs(actual, original.outputs)
                            for output, reference, backing in zip(actual, expected, guards):
                                np.testing.assert_allclose(output[0], reference[0], rtol=3e-3, atol=3e-5)
                                np.testing.assert_array_equal(backing[:, 1::2], 1234)
                            for a, copy in zip(arrays, before):
                                np.testing.assert_array_equal(a, copy)
                        with original._claim_all(), self.assertRaises(RuntimeError):
                            optimized()
                        records.append(dict(backend=backend, dtype=dtype, sharing=sharing,
                                            replays=3, previous_extra_workspace=old_bytes,
                                            plan=plan.to_dict()))
                        print('DAG_PREPARATION_CASE_PASS', backend, dtype, sharing, flush=True)
        (root/'correctness.json').write_text(json.dumps(dict(status='passed', cases=records), indent=2)+'\n')

    def test_writer_versions_and_managed_call(self):
        compiler = Compiler()
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for backend in ('llvm', 'c'):
                original, kernels, values, _ = matrices(compiler, pool, 'f32', backend, 'both')
                a, b = values[0]['a'], values[0]['b']
                writer_kernel = Kernel('modify_shared', input_tensor('x', b.shape)+1)
                writer = compiler.build(writer_kernel, backend=backend, target=pool.target, pool=pool,
                    schedule=writer_schedule(pool.target))
                modify = writer.prepare_launch(x=b, outputs=(b,))
                later = tuple(call.executable.prepare(**v) for call, v in zip(original.original_calls, values))
                graph = pool.prepare_graph((*original.original_calls, modify, *later), policy='ready',
                                           buffer_checks='native', dispatch='native')
                plan = graph.inspect_preparations()
                self.assertTrue(any(g['epoch'] == (2,) for g in plan.to_dict()['groups']))
                optimized = plan.prepare(buffer_checks='native', dispatch='native')
                for _ in range(2):
                    before = [k.interpret(**v)[0] for k, v in zip(kernels, values)]
                    optimized()
                    after = [k.interpret(**v)[0] for k, v in zip(kernels, values)]
                    for call, ref in zip(original.original_calls, before):
                        np.testing.assert_allclose(call.outputs[0], ref, rtol=3e-3, atol=3e-5)
                    for call, ref in zip(later, after):
                        np.testing.assert_allclose(call.outputs[0], ref, rtol=3e-3, atol=3e-5)
                print('DAG_PREPARATION_WRITER_PASS', backend, flush=True)

    def test_complete_program_timing_preserves_all_results(self):
        compiler, records = Compiler(), []
        timer = NativeTimer(compiler)
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'graph-preparation'
        root.mkdir(parents=True, exist_ok=True)
        with NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for backend in ('llvm', 'c'):
                for shape in ((17, 19, 33), (384, 512, 128)):
                    original, kernels, values, _ = matrices(compiler, pool, 'f32', backend, 'a', shape, guarded=False)
                    plan = original.inspect_preparations()
                    optimized = plan.prepare(buffer_checks='native', dispatch='native')
                    paths = dict(original=original, shared=optimized)
                    samples = {name: [] for name in paths}
                    for call in paths.values():
                        call()
                    order = []
                    for round_index in range(32):
                        names = ('original', 'shared') if round_index % 4 in (0, 3) else ('shared', 'original')
                        order.append(names)
                        for name in names:
                            samples[name].append(timer.measure(paths[name], 8))
                    for outputs, kernel, arrays in zip(optimized.outputs, kernels, values):
                        np.testing.assert_allclose(outputs[0], kernel.interpret(**arrays)[0], rtol=3e-3, atol=3e-5)
                    medians = {name: statistics.median(rows) for name, rows in samples.items()}
                    records.append(dict(backend=backend, shape=shape, plan=plan.to_dict(), order=order,
                        repetitions=8, samples_ns=samples, median_ns=medians,
                        ratio=medians['original']/medians['shared']))
                    print('DAG_PREPARATION_TIMING_PASS', backend, shape, records[-1]['ratio'], flush=True)
        (root/'timing.json').write_text(json.dumps(dict(status='passed', cases=records,
            release_accepted=False, vendor_comparison=False), indent=2)+'\n')


if __name__ == '__main__':
    unittest.main()
