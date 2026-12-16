"""Invocation-local native grid bindings, ownership and failure cleanup."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import os
import threading
import unittest
from _test_compat import enter_context

from aks.grid_launch import _GridPointer, _GridStage, _NativeGrid
from aks.pool import NativePool, _Task, _Result
from aks.runtime import Compiler
from test_grid_window import FUNCTION, run_grid


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native grid runtime')
class BoundGridTests(unittest.TestCase):
    def setUp(self):
        self.compiler = Compiler()
        self.pool = enter_context(self, NativePool(4, compiler=self.compiler))
        self.run = self.pool._handle.aks_pool_run_grid_bound
        self.run.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(_Task), C.c_uint64, C.POINTER(_Result)]
        self.run.restype = C.c_int
        self.state = dict(fail=False, block=False)
        self.entered, self.release = threading.Event(), threading.Event()
        self.addCleanup(self.release.set)
        self.errors = []

        def invoke(inputs, outputs, strides, workspace):
            try:
                index = C.cast(inputs[0], C.POINTER(C.c_int32))[0]
                if self.state['block']:
                    self.entered.set()
                    if not self.release.wait(5): return 91
                if self.state['fail'] and index == 11: return 73
                value = C.cast(inputs[1], C.POINTER(C.c_int32))[0]
                scratch = C.cast(workspace, C.POINTER(C.c_int32))
                scratch[0] = value + index + strides[0]
                C.cast(outputs[0], C.POINTER(C.c_int32))[0] = scratch[0]
                return 0
            except BaseException as error:
                self.errors.append(error)
                return 97

        self.callback = FUNCTION(invoke)
        self.function = C.cast(self.callback, C.c_void_p)
        self.initial = self.binding(10, 3)
        inputs = (_GridPointer * 2)(_GridPointer(0, 0), _GridPointer(0, -1))
        outputs = (_GridPointer * 1)(_GridPointer(4, -1))
        stages = (_GridStage * 1)(_GridStage(self.initial[0][0], inputs, 2, outputs, 1, 4, None, 0))
        self.graph = _NativeGrid(self.pool, stages, (37,))
        self.graph._errors = self.errors

    def binding(self, value, stride):
        data = C.c_int32(value)
        output, workspace = (C.c_int32 * 37)(), (C.c_int32 * 37)()
        inputs = (C.c_void_p * 2)(None, C.addressof(data))
        outputs = (C.c_void_p * 1)(C.addressof(output))
        strides = (C.c_int64 * 1)(stride)
        tasks = (_Task * 1)(_Task(self.function, inputs, outputs, strides, C.addressof(workspace)))
        return tasks, output, (data, workspace, inputs, outputs, strides)

    def execute(self, binding, pool=None):
        pool = pool or self.pool
        result = _Result()
        with pool._borrow():
            status = self.run(pool._pointer, self.graph._pointer, binding[0], len(binding[0]), C.byref(result))
        if self.errors: raise self.errors[0]
        return status, result

    def assert_unbound(self):
        self.assertEqual(run_grid(self.pool, self.graph)[0], 1)

    def test_rebinds_addresses_strides_workspace_and_clears_replay(self):
        for value, stride in ((20, 1), (-7, 5), (100, 0)):
            binding = self.binding(value, stride)
            status, result = self.execute(binding)
            self.assertEqual((status, result.completed), (0, 37))
            self.assertEqual(list(binding[1]), [value+stride+i for i in range(37)])
            self.assertEqual(list(binding[2][1]), list(binding[1]))
            self.assert_unbound()

    def test_rejected_binding_does_not_change_original_template(self):
        for change in ('count', 'function', 'inputs', 'outputs', 'workspace_overflow', 'output_overflow'):
            binding = self.binding(40, 5)
            task = binding[0][0]
            count = 1
            if change == 'count': count = 0
            elif change == 'function': task.function = None
            elif change == 'inputs': task.inputs = None
            elif change == 'outputs': task.outputs = None
            elif change == 'workspace_overflow': task.workspace = C.c_void_p(-1).value
            else: task.outputs[0] = C.c_void_p(-1).value
            result = _Result()
            with self.pool._borrow():
                status = self.run(self.pool._pointer, self.graph._pointer, binding[0], count, C.byref(result))
            self.assertEqual(status, 1, change)
            self.assertEqual(result.completed, 0)
            status, result = run_grid(self.pool, self.graph)
            self.assertEqual((status, result.completed), (0, 37))
            self.assertEqual(list(self.initial[1]), [13+i for i in range(37)])

    def test_failure_clears_binding_and_new_call_recovers(self):
        self.state['fail'] = True
        status, result = self.execute(self.binding(5, 1))
        self.assertEqual((status, result.failed_task, result.task_status), (3, 11, 73))
        self.assert_unbound()
        self.state['fail'] = False
        status, result = self.execute(self.binding(7, 2))
        self.assertEqual((status, result.completed), (0, 37))
        self.assert_unbound()

    def test_cancellation_drains_then_clears_binding(self):
        self.state['block'] = True
        binding = self.binding(5, 3)
        with ThreadPoolExecutor(1) as executor:
            future = executor.submit(self.execute, binding)
            try:
                self.assertTrue(self.entered.wait(3))
                self.assertTrue(self.pool.cancel())
                self.assertFalse(future.done())
            finally:
                self.release.set()
            status, result = future.result(10)
        self.assertEqual(status, 4)
        self.assertLessEqual(result.completed, 4)
        self.assert_unbound()
        self.state['block'] = False
        self.assertEqual(self.execute(binding)[0], 0)

    def test_shared_template_binds_under_ownership_across_pools(self):
        with NativePool(2, compiler=self.compiler) as other, ThreadPoolExecutor(2) as executor:
            for _ in range(3):
                first, second = self.binding(10, 3), self.binding(100, 9)
                futures = [executor.submit(self.execute, binding, pool)
                           for binding, pool in ((first, self.pool), (second, other))]
                for future in futures:
                    status, result = future.result(10)
                    self.assertEqual((status, result.completed), (0, 37))
                self.assertEqual(list(first[1]), [13+i for i in range(37)])
                self.assertEqual(list(second[1]), [109+i for i in range(37)])
                self.assert_unbound()


if __name__ == '__main__': unittest.main()
