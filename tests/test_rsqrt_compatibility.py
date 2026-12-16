"""Old root artifacts retain exact reconstruction without changing new JITs."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import threading
import unittest

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.graph import _dependency_plan
from aks.graph_preparation import _PreparationBinding, _inspect_preparation_bindings
from aks.sve_root_math import _legacy_lower, legacy_program
from test_auto_schedule import TARGET, offline_compiler


class RsqrtCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.kernel = Kernel('root_compatibility', 1/input_tensor('x', (513,)).sqrt())
        self.schedule = Schedule(matrix_engine='sve', tile=(1,64,1), math_mode='fast')

    def source(self):
        return VectorCEmitter().emit(lower_sve(self.kernel, self.schedule, TARGET))

    def test_legacy_scope_restores_on_failure_and_is_thread_local(self):
        current = self.source()
        self.assertNotIn('rsqrts', current)
        started, finished = threading.Event(), threading.Event()
        def old():
            def lower():
                started.set()
                if not finished.wait(10):
                    raise RuntimeError('concurrent lowering did not finish')
                return self.source()
            return _legacy_lower(lower)
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(old)
            self.assertTrue(started.wait(10))
            try:
                self.assertEqual(self.source(), current)
            finally:
                finished.set()
            self.assertIn('rsqrts', future.result())
        def fail():
            raise RuntimeError('expected failure')
        with self.assertRaisesRegex(RuntimeError, 'expected failure'):
            _legacy_lower(fail)
        self.assertEqual(self.source(), current)
        self.assertIsNone(legacy_program(self.kernel, replace(self.schedule, math_mode='strict'), TARGET))

    def test_preparation_inspection_accepts_only_exact_old_source(self):
        compiler = offline_compiler()
        data, output = np.ones(513, 'f4'), np.empty(513, 'f4')
        for backend, emitter in (('c',VectorCEmitter()),('llvm',VectorLLVMEmitter())):
            program = legacy_program(self.kernel, self.schedule, TARGET)
            source = emitter.emit(program)
            metadata = compiler._source_metadata(program, backend, TARGET, source, kernel=self.kernel)
            binding = _PreparationBinding(self.kernel, metadata, (data,), (output,), program.workspace_bytes)
            _inspect_preparation_bindings((binding,), _dependency_plan(1, {}), compiler, TARGET)
            corrupted = replace(binding, metadata={**metadata, 'source_sha256':'0'*64})
            with self.assertRaisesRegex(ValueError, 'differs from current compiler'):
                _inspect_preparation_bindings((corrupted,), _dependency_plan(1, {}), compiler, TARGET)


if __name__ == '__main__':
    unittest.main()
