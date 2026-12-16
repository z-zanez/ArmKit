import gc
from types import SimpleNamespace
import unittest
import weakref

import numpy as np

from aks.runtime import PreparedCall


class ABIPreparationTests(unittest.TestCase):
    def prepare(self, arrays, outputs, workspace):
        self.calls = []
        def invoke(inputs, outputs, strides, pointer):
            self.calls.append(pointer.value)
            return 0
        executable = SimpleNamespace(_check_target=lambda current: None, _call=invoke)
        return PreparedCall(executable, arrays, outputs, workspace)

    def test_descriptors_match_input_output_order_and_strides(self):
        arrays = [np.arange(30, dtype=np.float32).reshape(5, 6).T,
                  np.arange(14, dtype=np.int8)[::-2], np.array(2, dtype=np.float64)]
        outputs = [np.empty((6, 5), np.float32), np.empty(7, np.int32)]
        scratch = np.empty(128, np.uint8)
        call = self.prepare(arrays, outputs, scratch)
        self.assertEqual(list(call._inputs), [a.ctypes.data for a in arrays])
        self.assertEqual(list(call._outputs), [a.ctypes.data for a in outputs])
        self.assertEqual(list(call._strides), [s // a.itemsize for a in arrays for s in a.strides])
        self.assertEqual(call._workspace_pointer.value, scratch.ctypes.data)
        self.assertEqual(call(), tuple(outputs))
        self.assertEqual(self.calls, [scratch.ctypes.data])

    def test_empty_descriptors_and_zero_workspace(self):
        scratch = np.empty(0, np.uint8)
        call = self.prepare([], [], scratch)
        self.assertEqual(list(call._inputs), [])
        self.assertEqual(list(call._outputs), [])
        self.assertEqual(list(call._strides), [])
        self.assertEqual(call(), ())

    def test_snapshot_owns_storage_and_replay_allows_new_contents(self):
        array, scratch = np.ones(8, np.float32), np.empty(32, np.uint8)
        reference, workspace_reference = weakref.ref(array), weakref.ref(scratch)
        call = self.prepare([array], [np.empty_like(array)], scratch)
        del array, scratch
        gc.collect()
        self.assertIsNotNone(reference())
        self.assertIsNotNone(workspace_reference())
        call.inputs[0][:] = 12
        call()
        del call
        gc.collect()
        self.assertIsNone(reference())
        self.assertIsNone(workspace_reference())

    def test_metadata_mutations_are_rejected_before_using_snapshot(self):
        for location in ('input', 'output', 'workspace'):
            for change in ('shape', 'dtype', 'writable', 'pointer'):
                with self.subTest(location=location, change=change):
                    arrays = [np.ones(8, np.float32), np.empty(8, np.float32), np.empty(32, np.uint8)]
                    call = self.prepare(arrays[:1], arrays[1:2], arrays[2])
                    array = arrays[('input', 'output', 'workspace').index(location)]
                    if change == 'shape': array.shape = (2, array.size // 2)
                    elif change == 'dtype': array.dtype = np.uint16
                    elif change == 'writable': array.flags.writeable = False
                    else:
                        # Make the pointer change deterministic without reading freed storage.
                        call._signatures = tuple((s[0] + 64, *s[1:]) if a is array else s
                                                 for a, s in zip(call._buffers, call._signatures))
                    with self.assertRaises(ValueError): call()
                    self.assertEqual(self.calls, [])

    def test_subclasses_retain_ctypes_access(self):
        class Array(np.ndarray):
            reads = 0
            @property
            def ctypes(self):
                self.reads += 1
                return super().ctypes
        arrays = [np.ones(8, np.float32).view(Array) for _ in range(3)]
        call = self.prepare(arrays[:1], arrays[1:2], arrays[2])
        self.assertEqual([a.reads for a in arrays], [1, 1, 0])
        self.assertIsNone(call._workspace_pointer)
        call()
        self.assertEqual([a.reads for a in arrays], [1, 1, 1])

    def test_failure_releases_call_claim(self):
        call = self.prepare([np.ones(8, np.float32)], [np.empty(8, np.float32)], np.empty(0, np.uint8))
        call.executable._call = lambda *args: 7
        with self.assertRaisesRegex(RuntimeError, 'status 7'): call()
        call.executable._call = lambda *args: 0
        call()


if __name__ == '__main__': unittest.main()
