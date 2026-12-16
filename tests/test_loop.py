"""Compact loop contracts with explicit reference callbacks and native gates."""

import ctypes
import gc
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from aks import Kernel, Loop, LoopBinding, LoopCall, Schedule, input_tensor
from aks.pool import PoolError, _Result, _Task
from test_auto_schedule import TARGET
from test_sequence import FUNCTION
import test_group


def install_reference_loop(pool):
    """Test-only descriptor interpreter; this is not a production fallback."""
    state = dict(plans={}, destroyed=[], submissions=0, counter=0)

    def create(nodes, count, axes, pointer):
        state['counter'] += 1
        identity = state['counter']
        records = []
        for node in nodes:
            tasks = []
            for j in range(node.task_count):
                source = node.tasks[j]
                tasks.append((source.task.function, tuple(source.task.inputs[i] for i in range(source.input_count)),
                    tuple(source.task.outputs[i] for i in range(source.output_count)),
                    tuple(source.task.strides[i] for i in range(source.stride_count)), source.task.workspace,
                    tuple(source.deltas[i] for i in range((source.input_count+source.output_count)*axes))))
            records.append((node.kind, node.axis, node.count, node.start, node.step, tasks, node.policy))
        state['plans'][identity] = records, axes
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_void_p))[0] = identity
        return 0

    def run(pointer, program, result):
        state['submissions'] += 1
        nodes, axes = state['plans'][program.value]
        out = ctypes.cast(result, ctypes.POINTER(_Result)).contents
        out.completed, out.failed_task, out.task_status = 0, 2**64-1, 0
        indices, stack, pc = [0]*axes, [], 0
        while pc < len(nodes):
            kind, axis, count, start, step, records, policy = nodes[pc]
            if kind == 1:
                if count:
                    stack.append([pc, count])
                    indices[axis] = start
                else:
                    depth = 1
                    while depth:
                        pc += 1
                        depth += 1 if nodes[pc][0] == 1 else -1 if nodes[pc][0] == 2 else 0
            elif kind == 2:
                entry = stack[-1]
                entry[1] -= 1
                _, axis, _, _, step, _, _ = nodes[entry[0]]
                if entry[1]:
                    indices[axis] += step
                    pc = entry[0]
                else:
                    stack.pop()
                    indices[axis] = 0
            else:
                for function, inputs, outputs, strides, scratch, delta in records:
                    pointers = tuple(p+sum(delta[j*axes+a]*indices[a] for a in range(axes))
                                     for j, p in enumerate(inputs+outputs))
                    ins = (ctypes.c_void_p*len(inputs))(*pointers[:len(inputs)])
                    outs = (ctypes.c_void_p*len(outputs))(*pointers[len(inputs):])
                    steps = (ctypes.c_int64*len(strides))(*strides)
                    status = FUNCTION(function)(ins, outs, steps, scratch)
                    if status:
                        out.failed_task, out.task_status = out.completed, status
                        return 3
                    out.completed += 1
            pc += 1
        return 0

    pool._handle.aks_loop_create = create
    pool._handle.aks_pool_run_loop = run
    pool._handle.aks_loop_destroy = lambda pointer: state['destroyed'].append(pointer.value) or 0
    state['region_callbacks'] = []

    def region_task(pointer, output):
        def execute(*_):
            result = _Result()
            status = run(pool._pointer, pointer, ctypes.byref(result))
            return result.task_status if status else 0
        callback = FUNCTION(execute)
        state['region_callbacks'].append(callback)
        ctypes.cast(output, ctypes.POINTER(_Task))[0] = _Task(ctypes.cast(callback, ctypes.c_void_p), None, None, None, None)
        return 0
    pool._handle.aks_loop_region_task = region_task
    return state


class LoopTests(unittest.TestCase):
    def setUp(self):
        fixture = test_group.GroupTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture, self.pool, self.compiler = fixture, fixture.pool, fixture.compiler
        self.pool.compiler = self.compiler
        self.state = install_reference_loop(self.pool)

    def pointwise(self, shape, *, threads=1):
        x = input_tensor('x', shape)
        schedule = Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided', threads=threads,
                            task_rows=1 if threads > 1 else 0)
        return self.compiler.build(Kernel('loop_pointwise', x*2+1), schedule=schedule,
            backend='llvm', target=TARGET, **({'pool': self.pool} if threads > 1 else {}))

    def test_nested_negative_strides_and_repeat_without_expansion(self):
        x = np.arange(6*12, dtype='f4').reshape(6, 12)
        y = np.full_like(x, -9)
        call = self.pointwise((2, 3)).prepare(x=x[:2, 2::-1], outputs=(y[:2, :3],))
        template = LoopCall(call, (LoopBinding(x, (x.strides[0]*2, 12)),),
                            (LoopBinding(y, (y.strides[0]*2, 12)),))
        body = (Loop(0, 3, (Loop(1, 4, (template,), start=3, step=-1),)),)
        plan = self.pool.prepare_loop(body)
        self.assertEqual((plan.descriptor_count, plan.template_task_count, plan.task_count), (5, 1, 12))
        for _ in range(2):
            result = plan()
            self.assertIs(result[0][0], call.outputs[0])
            np.testing.assert_array_equal(y, (x.reshape(6, 4, 3)[:, :, ::-1]*2+1).reshape(6, 12))
            x += 7
        self.assertEqual(self.state['submissions'], 2)
        self.assertFalse(self.fixture.errors)

    def test_managed_matrix_then_vector_and_shared_scratch(self):
        a = np.arange(4*6*3, dtype='f4').reshape(4, 6, 3)/25
        b = np.arange(3*5, dtype='f4').reshape(3, 5)/17
        y, z = np.empty((4, 6, 5), 'f4'), np.empty((4, 6, 5), 'f4')
        schedule = Schedule(matrix_engine='sme', threads=2, task_rows=2, output_layout='strided')
        mat = self.compiler.build(test_group.matrix('loop_mat', 6, 5, 3), schedule=schedule,
                                  backend='llvm', target=TARGET, pool=self.pool)
        mul = mat.prepare_launch(a=a[0], b=b, outputs=(y[0],))
        vec = self.pointwise((6, 5), threads=2).prepare_launch(x=y[0], outputs=(z[0],))
        body = (Loop(0, 4, (
            LoopCall(mul, (LoopBinding(a, (a.strides[0],)), None), (LoopBinding(y, (y.strides[0],)),)),
            LoopCall(vec, (LoopBinding(y, (y.strides[0],)),), (LoopBinding(z, (z.strides[0],)),)),
        )),)
        plan = self.pool.prepare_loop(body)
        for _ in range(2):
            plan()
            np.testing.assert_allclose(z, (a@b)*2+1, rtol=1e-6)
            a *= -.25
        with mul._guard._claim(), self.assertRaises(RuntimeError): plan()
        self.assertFalse(self.fixture.errors)

    def test_inplace_bindings_and_parent_lifetime_guard(self):
        x = np.ones((5, 4), 'f4')
        call = self.pointwise((4,)).prepare(x=x[0], outputs=(x[0],))
        binding = LoopBinding(x, (16,))
        plan = self.pool.prepare_loop((Loop(0, 5, (LoopCall(call, (binding,), (binding,)),)),))
        plan()
        np.testing.assert_array_equal(x, 3)
        x.shape = (4, 5)
        with self.assertRaisesRegex(ValueError, 'metadata'): plan()
        x.shape = (5, 4)
        x.flags.writeable = False
        with self.assertRaisesRegex(ValueError, 'metadata'): plan()
        x.flags.writeable = True
        plan()
        np.testing.assert_array_equal(x, 7)
        reference = weakref.ref(x)
        del x, binding
        gc.collect()
        self.assertIsNotNone(reference())
        plan()

    def test_bounds_aliases_alignment_and_inactive_axes(self):
        x = np.arange(32, dtype='f4')
        y = np.empty_like(x)
        call = self.pointwise((4,)).prepare(x=x[:4], outputs=(y[:4],))
        def build(input_delta, output_delta, count=3, parent=y):
            return self.pool.prepare_loop((Loop(0, count, (LoopCall(call,
                (LoopBinding(x, (input_delta,)),), (LoopBinding(parent, (output_delta,)),)),)),))
        with self.assertRaisesRegex(ValueError, 'allocation'): build(64, 16)
        with self.assertRaisesRegex(ValueError, 'allocation'): build(-16, 16)
        with self.assertRaisesRegex(ValueError, 'alignment'): build(3, 16)
        with self.assertRaisesRegex(ValueError, 'allocation'): build(16, 16, parent=x)
        with self.assertRaisesRegex(ValueError, 'inactive'):
            self.pool.prepare_loop((Loop(1, 1, (LoopCall(call, (LoopBinding(x, (4, 0)),), (None,)),)),))
        with self.assertRaisesRegex(ValueError, 'rank'):
            self.pool.prepare_loop((Loop(0, 1, (LoopCall(call, (LoopBinding(x, (4, 0)),)),)),))
        overlap = self.pointwise((4,)).prepare(x=x[:4], outputs=(x[16:20],))
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.pool.prepare_loop((Loop(0, 5, (LoopCall(overlap, (LoopBinding(x, (16,)),), (None,)),)),))
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            # Distinct read views alias and would move inconsistently in child views.
            a, b = input_tensor('a', (4,)), input_tensor('b', (4,))
            exe = self.compiler.build(Kernel('ambiguous', a+b), schedule=Schedule(output_layout='strided'),
                                      backend='llvm', target=TARGET)
            same = exe.prepare(a=x[:4], b=x[:4])
            self.pool.prepare_loop((Loop(0, 2, (LoopCall(same, (LoopBinding(x, (16,)), None)),)),))

    def test_workspace_swept_overlap_and_reentry(self):
        storage = np.arange(256, dtype='f4')
        output = np.empty(4, 'f4')
        call = self.pointwise((4,)).prepare(x=storage[:4], outputs=(output,), workspace=storage[16:])
        with self.assertRaisesRegex(ValueError, 'workspace'):
            self.pool.prepare_loop((Loop(0, 5, (LoopCall(call, (LoopBinding(storage, (16,)),)),)),))
        valid = self.pool.prepare_loop((Loop(0, 2, (LoopCall(call),)),))
        with call._claim(), self.assertRaises(RuntimeError): valid()
        valid()
        self.pool.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'): valid()

    def test_empty_counts_huge_reuse_and_invalid_structure(self):
        x = np.zeros(4, 'f4')
        call = self.pointwise((4,)).prepare(x=x, outputs=(x,))
        empty = self.pool.prepare_loop((Loop(0, 0, (LoopCall(call),)),))
        empty()
        np.testing.assert_array_equal(x, 0)
        huge = self.pool.prepare_loop((Loop(0, 10**12, (LoopCall(call),)),))
        self.assertEqual((huge.descriptor_count, huge.template_task_count, huge.task_count), (3, 1, 10**12))
        self.assertEqual(self.pool.prepare_loop(())(), ())
        with self.assertRaisesRegex(ValueError, 'distinct'):
            self.pool.prepare_loop((Loop(0, 2, (Loop(0, 3, (LoopCall(call),)),)),))
        with self.assertRaisesRegex(ValueError, 'uint64'):
            self.pool.prepare_loop((Loop(0, 2**63, (Loop(1, 3, (LoopCall(call),)),)),))
        for kwargs in (dict(axis=True, count=1), dict(axis=0, count=-1), dict(axis=0, count=2, start=2**63-1)):
            with self.assertRaises(ValueError): Loop(body=(), **kwargs)

    def test_error_indices_stop_later_iterations_and_replay(self):
        x = np.zeros(4, 'f4')
        call = self.pointwise((4,)).prepare(x=x, outputs=(x,))
        original = call.executable._call
        calls = []
        def fail(*args):
            calls.append(1)
            return 71 if len(calls) == 3 else original(*args)
        call.executable._call = FUNCTION(fail)
        plan = self.pool.prepare_loop((Loop(0, 5, (LoopCall(call),)),))
        with self.assertRaises(PoolError) as error: plan()
        self.assertEqual((error.exception.completed, error.exception.failed_task, error.exception.task_status), (2, 2, 71))
        np.testing.assert_array_equal(x, 3)
        plan()
        np.testing.assert_array_equal(x, 127)
        self.assertEqual(len(calls), 8)

    def test_native_bridge_and_old_runtime(self):
        x = np.ones(4, 'f4')
        call = self.pointwise((4,)).prepare(x=x)
        with patch('aks.buffer_guard.prepare_native_loop_dispatch', return_value=(lambda: None,)*3) as bridge:
            plan = self.pool.prepare_loop((Loop(0, 4, (LoopCall(call),)),), dispatch='native')
            plan()
            bridge.assert_called_once()
            bridge.reset_mock()
        del plan
        gc.collect()
        self.assertTrue(self.state['destroyed'])
        del self.pool._handle.aks_loop_create
        with self.assertRaisesRegex(NotImplementedError, 'predates'): self.pool.prepare_loop(())

    def test_regions_interleaved_batches_disjoint_writes_and_guards(self):
        x = np.arange(3*6*3, dtype='f4').reshape(3, 6, 3)
        y = np.empty_like(x)
        loops = []
        for start in (0, 2):
            call = self.pointwise((1, 3)).prepare(x=x[0, :1], outputs=(y[0, :1],))
            binding = lambda a: LoopBinding(a, (a.strides[0], a.strides[1]))
            body = LoopCall(call, (binding(x),), (binding(y),))
            loops.append(self.pool.prepare_loop((Loop(0, 3, (Loop(1, 2 if start == 0 else 4,
                (body,), start=start),)),)))
        regions = self.pool.prepare_regions(loops)
        self.assertEqual((regions.task_count, regions.expanded_tasks), (2, 18))
        for _ in range(2):
            regions()
            np.testing.assert_array_equal(y, x*2+1)
            x *= -.5
        x.shape = (18, 3)
        with self.assertRaisesRegex(ValueError, 'metadata'): regions()
        x.shape = (3, 6, 3)
        with self.assertRaisesRegex(ValueError, 'distinct'): self.pool.prepare_regions((loops[0], loops[0]))
        duplicate = self.pool.prepare_loop(loops[0]._body)
        with self.assertRaisesRegex(ValueError, 'overlap'): self.pool.prepare_regions((loops[0], duplicate))

    def test_regions_reject_cross_region_scratch_and_inner_parallelism(self):
        x, y = np.ones((4, 3), 'f4'), np.empty((4, 3), 'f4')
        first = self.pointwise((2, 3), threads=2).prepare_launch(x=x[:2], outputs=(y[:2],))
        loop = self.pool.prepare_loop((LoopCall(first),))
        with self.assertRaisesRegex(ValueError, 'serial-only'): self.pool.prepare_regions((loop,))
        serial = self.pointwise((2, 3)).prepare(x=x[:2], outputs=(y[:2],))
        loop = self.pool.prepare_loop((LoopCall(serial),))
        consumer = self.pointwise((2, 3)).prepare(x=y[:2], outputs=(y[2:],))
        other = self.pool.prepare_loop((LoopCall(consumer),))
        with self.assertRaisesRegex(ValueError, 'overlap'): self.pool.prepare_regions((loop, other))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Linux runtime required')
class NativeLoopTests(unittest.TestCase):
    def test_generated_coarse_regions_and_native_timing(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.native_timing import NativeTimer
        compiler = Compiler()
        x = np.arange(8*17*5, dtype='f4').reshape(8, 17, 5)
        y = np.empty_like(x)
        tensor = input_tensor('x', (17, 5))
        with NativePool(2, compiler=compiler) as pool:
            for backend in ('llvm', 'c'):
                executable = compiler.build(Kernel('region_native', tensor*2+1), backend=backend,
                                            schedule=Schedule(output_layout='strided'))
                loops = []
                for start in (0, 4):
                    call = executable.prepare(x=x[0], outputs=(y[0],))
                    body = LoopCall(call, (LoopBinding(x, (x.strides[0],)),), (LoopBinding(y, (y.strides[0],)),))
                    loops.append(pool.prepare_loop((Loop(0, 4, (body,), start=start),)))
                regions = pool.prepare_regions(loops, buffer_checks='native', dispatch='native')
                for policy in ('static', 'dynamic', 'caller'):
                    regions(policy=policy)
                    np.testing.assert_array_equal(y, x*2+1)
                    x *= -.5
                self.assertGreater(NativeTimer(compiler).measure(regions, 3), 0)
                np.testing.assert_array_equal(y, x*2+1)

    def test_native_failure_cancellation_replay_and_fork(self):
        import aks.pool as module
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        with NativePool(1, compiler=compiler) as pool:
            binary = compiler.cache / 'loop-pool-probe'
            source = Path(__file__).parent / 'native/loop_pool.cpp'
            native = Path(module.__file__).parent / 'native'
            command = [compiler.identity['compiler'], *compiler.toolchain.flags, '-std=c++17', '-pthread',
                       '-I'+str(native), str(source), str(pool.library), '-lstdc++',
                       '-Wl,-rpath,'+str(pool.library.parent), '-o', str(binary)]
            if os.environ.get('AKS_GCC_ROOT'):
                command.append('-Wl,-rpath,'+str(Path(os.environ['AKS_GCC_ROOT']) / 'lib64'))
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
            result = subprocess.run([str(binary)], check=True, capture_output=True, text=True, timeout=45)
            self.assertIn('LOOP_POOL_PASS', result.stdout)
            print(result.stdout, end='')

    def test_generated_serial_and_managed_loop_native_dispatch(self):
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        x = np.arange(7*17*5, dtype='f4').reshape(7, 17, 5)
        y = np.empty_like(x)
        tensor = input_tensor('x', (17, 5))
        with NativePool(2, compiler=compiler) as pool:
            for backend in ('llvm', 'c'):
                for threads in (1, 2):
                    schedule = Schedule(output_layout='strided', threads=threads, task_rows=8 if threads > 1 else 0)
                    exe = compiler.build(Kernel('loop_native', tensor*2+1), backend=backend, schedule=schedule,
                                         **({'pool': pool} if threads > 1 else {}))
                    prepare = exe.prepare_launch if threads > 1 else exe.prepare
                    call = prepare(x=x[0], outputs=(y[0],))
                    template = LoopCall(call, (LoopBinding(x, (x.strides[0],)),), (LoopBinding(y, (y.strides[0],)),))
                    plan = pool.prepare_loop((Loop(0, 7, (template,)),), buffer_checks='native', dispatch='native')
                    for _ in range(2):
                        plan()
                        np.testing.assert_array_equal(y, x*2+1)
                        x *= -.5
                    from aks.native_timing import NativeTimer
                    self.assertGreater(NativeTimer(compiler).measure(plan, 3), 0)
                    np.testing.assert_array_equal(y, x*2+1)


if __name__ == '__main__': unittest.main()
