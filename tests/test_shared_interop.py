"""Scheduled shared-stage composition, DLPack ownership and NUMA transfer."""
import ctypes
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import numpy.testing

from aks import (AsyncRuntime, Kernel, NumaAllocator, NumaBufferPool,
                 OperatorBundle, Schedule, export_bundle, input_tensor)
from aks.memory import MemoryTopology
from aks.pool import NativePool, PoolError
from aks.runtime import Compiler
from test_preparation import matrix


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled native validation required')
class SharedInteropTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'shared-interop'
        cls.root.mkdir(parents=True)
        cls.compiler = Compiler()
        cls.cpus = sorted(os.sched_getaffinity(0))[:4]
        if len(cls.cpus) != 4: raise RuntimeError('four allocated CPUs required')

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_managed_sequences_preserve_dependency_and_failure_boundaries(self):
        records = []
        graph1, graph2 = matrix('f32', (17, 19, 13)), matrix('f32', (17, 11, 19))
        rng = np.random.default_rng(189)
        a = rng.integers(-2, 3, (17, 13)).astype('f4')
        b = rng.integers(-2, 3, (13, 19)).astype('f4')
        c = rng.integers(-2, 3, (19, 11)).astype('f4')
        x = input_tensor('x', (17, 11))
        tail_graph = Kernel('sequence_epilogue', (x + 1) * 2)
        with NativePool(2, cpus=self.cpus[2:], compiler=self.compiler) as pool:
            for backend in ('c', 'llvm'):
                tail_exe = self.compiler.build(tail_graph, backend=backend)
                for policy in ('static', 'dynamic', 'caller'):
                    base = Schedule(matrix_engine='sme', tile=(16, 32, 32), threads=2,
                                    task_rows=16, shared_packing=True, task_policy=policy)
                    first = self.compiler.build(graph1, schedule=base, backend=backend, pool=pool)
                    for second_shared in (False, True):
                        second = self.compiler.build(graph2, schedule=replace(base, shared_packing=second_shared),
                                                     backend=backend, pool=pool)
                        scratch = np.empty(max(first.workspace_bytes, second.workspace_bytes), 'u1')
                        for mode in ('ctypes', 'native'):
                            check = 'python' if mode == 'ctypes' else 'native'
                            call1 = first.prepare_launch(a=a, b=b, workspace=scratch)
                            call2 = second.prepare_launch(a=call1.outputs[0], b=c, workspace=scratch)
                            tail = tail_exe.prepare(x=call2.outputs[0])
                            plan = pool.prepare_sequence((call1, call2, tail), buffer_checks=check, dispatch=mode)
                            self.assertEqual(len(plan._native_stages), 5 if second_shared else 4)
                            for step in range(3):
                                a[:] = rng.integers(-2, 3, a.shape)
                                scratch.fill(0xA5)
                                plan()
                                reference = ((a.astype('f8') @ b.astype('f8')) @ c.astype('f8') + 1) * 2
                                np.testing.assert_array_equal(tail.outputs[0], reference)
                            original = plan._tasks[0].function
                            prototype = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
                                ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)
                            fail = prototype(lambda *_: 51)
                            plan._tasks[0].function = ctypes.cast(fail, ctypes.c_void_p).value
                            for out in (*call1.outputs, *call2.outputs, *tail.outputs): out.fill(-77)
                            try:
                                with self.assertRaises(PoolError): plan()
                                for out in (*call1.outputs, *call2.outputs, *tail.outputs):
                                    np.testing.assert_array_equal(out, -77)
                            finally: plan._tasks[0].function = original
                            plan()
                            np.testing.assert_array_equal(tail.outputs[0], reference)
                            self.assertEqual(pool._borrowed, 0)
                            self.assertTrue(all(not lock.locked() for lock in plan._claim_locks))
                            with AsyncRuntime(copy_cpu=self.cpus[0], compute_cpu=self.cpus[1]) as runtime:
                                runtime.submit(plan).wait(15)
                            np.testing.assert_array_equal(tail.outputs[0], reference)
                            name = f'sequence-{backend}-{policy}-{int(second_shared)}-{mode}'
                            export_bundle(first, self.root / (name + '-first'))
                            export_bundle(second, self.root / (name + '-second'))
                            export_bundle(tail_exe, self.root / (name + '-tail'))
                            records.append(dict(name=name, backend=backend, policy=policy,
                                second_shared=second_shared, mode=mode, stages=len(plan._native_stages),
                                replays=3, failure_barrier=True, recovery=True, async_sequence=True,
                                shared_scratch=True))
        with self.assertRaises(RuntimeError): plan()
        (self.root / 'sequences.json').write_text(json.dumps(records, indent=2) + '\n')

    def test_dlpack_zero_copy_ownership_and_shared_aot(self):
        import torch
        from aks.dlpack import DLPackRuntime
        torch.set_num_threads(1)
        runtime = DLPackRuntime(compiler=self.compiler)
        runtime.export(self.root / 'dlpack-runtime')
        records = []
        with NativePool(2, cpus=self.cpus[2:], compiler=self.compiler) as pool:
            for kind in ('f32', 'i8', 'scaled', 'f16', 'bf16'):
                dtype = 'i8' if kind == 'scaled' else kind
                graph = matrix(dtype, (17, 19, 13), block=(8, 8, 8) if kind == 'scaled' else None)
                inputs = {}
                for node in graph.inputs:
                    tdtype = {'f32': torch.float32, 'i8': torch.int8, 'f16': torch.float16,
                              'bf16': torch.bfloat16}[node.dtype.value]
                    storage = torch.ones((*node.shape[:-1], node.shape[-1]*2), dtype=tdtype)
                    inputs[node.attr('name')] = storage[..., ::2]
                for backend in ('c', 'llvm'):
                    for axis in (0, 1):
                        name = f'dlpack-{kind}-{backend}-{axis}'
                        schedule = Schedule(matrix_engine='sme', tile=(16, 32, 32), threads=2,
                            task_rows=16, task_axis=axis, shared_packing=True, output_layout='strided',
                            bf16_mode='sme-standard' if kind == 'bf16' else 'strict')
                        executable = self.compiler.build(graph, backend=backend, schedule=schedule, pool=pool)
                        outdtype = torch.int32 if kind == 'i8' else torch.float32
                        owner = torch.full((17, 38), 93, dtype=outdtype)
                        output = owner[:, ::2]
                        call = runtime.bind(executable).prepare(**inputs, outputs=(output,))
                        for repeat in range(3):
                            inputs['a'].add_(1)
                            result = call()[0]
                            values = {node.attr('name'): inputs[node.attr('name')].float().numpy().astype(node.dtype.numpy_name)
                                      for node in graph.inputs}
                            reference = graph.interpret(**values)[0]
                            self.assertEqual(torch.from_dlpack(result).data_ptr(), output.data_ptr())
                            np.testing.assert_array_equal(output.numpy(), reference)
                            self.assertTrue(torch.all(owner[:, 1::2] == 93).item())
                        export_bundle(executable, self.root / name)
                        with patch('subprocess.run', side_effect=AssertionError('shared AOT compiled')):
                            loaded = OperatorBundle(self.root / name).load(pool=pool)
                            runtime.bind(loaded)(**inputs, outputs=(output,))
                        np.testing.assert_array_equal(output.numpy(), reference)
                        del output, owner
                        gc.collect()
                        call()
                        np.testing.assert_array_equal(result.numpy(), reference)
                        records.append(dict(name=name, kind=kind, backend=backend, axis=axis,
                                            replays=3, zero_copy=True, owner_released=True,
                                            output_guards=True, aot=True))
        with self.assertRaises(RuntimeError): call()
        (self.root / 'dlpack.json').write_text(json.dumps(records, indent=2) + '\n')

    def test_shared_numa_transfers_replay_and_release(self):
        nodes = MemoryTopology.host().nodes
        records = []
        host = NumaBufferPool(NumaAllocator(nodes[0].node, budget_bytes=8*1024*1024))
        stage = NumaBufferPool(NumaAllocator(nodes[-1].node, budget_bytes=8*1024*1024))
        with host, stage, NativePool(2, cpus=self.cpus[2:], compiler=self.compiler) as pool:
            for kind in ('f32', 'i8', 'scaled', 'f16', 'bf16'):
                dtype = 'i8' if kind == 'scaled' else kind
                graph = matrix(dtype, (17, 19, 13), block=(8, 8, 8) if kind == 'scaled' else None)
                for backend in ('c', 'llvm'):
                    name = f'transfer-{kind}-{backend}'
                    schedule = Schedule(matrix_engine='sme', tile=(16, 32, 32), threads=2,
                        task_rows=16, shared_packing=True, bf16_mode='sme-standard' if kind == 'bf16' else 'strict')
                    executable = self.compiler.build(graph, backend=backend, schedule=schedule, pool=pool)
                    plans = []
                    for _ in range(2):
                        inputs = {n.attr('name'): host.zeros(n.shape, n.dtype.numpy_name) for n in graph.inputs}
                        for value in inputs.values(): value.fill(1)
                        plans.append(executable.prepare_transfer(stage, **inputs,
                                                                 buffer_checks='native', dispatch='native'))
                    with AsyncRuntime(copy_cpu=self.cpus[0], compute_cpu=self.cpus[1], max_pending=24) as runtime:
                        for repeat in range(3):
                            for plan in plans: plan.inputs[0][...] += 1
                            run = runtime.submit_transfers(plans, pipeline=True)
                            run.wait(20)
                            self.assertTrue(run.pipelined)
                            for plan in plans:
                                bound = {n.attr('name'): value for n, value in zip(graph.inputs, plan.inputs)}
                                np.testing.assert_array_equal(plan.outputs[0], graph.interpret(**bound)[0])
                    export_bundle(executable, self.root / name)
                    del plans, plan, bound, inputs, value, run
                    gc.collect()
                    self.assertEqual(host.stats['live_bytes'], 0)
                    self.assertEqual(stage.stats['live_bytes'], 0)
                    records.append(dict(name=name, kind=kind, backend=backend, plans=2, replays=3,
                                        pipelined=True, live_bytes_after=0))
        self.assertEqual(host.allocator.used_bytes, 0)
        self.assertEqual(stage.allocator.used_bytes, 0)
        (self.root / 'transfers.json').write_text(json.dumps(dict(cases=records,
            host_node=nodes[0].node, stage_node=nodes[-1].node, memory_kind='unclassified'), indent=2) + '\n')


if __name__ == '__main__': unittest.main()
