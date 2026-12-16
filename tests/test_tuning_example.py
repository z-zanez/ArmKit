from contextlib import redirect_stdout
import io
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks import Schedule, TuningConfig
from examples import tune_gemm


class RestoreExampleTests(unittest.TestCase):
    def run_example(self, compile_during_restore):
        result = SimpleNamespace(reused=True, configuration=TuningConfig(Schedule()))
        def restore(*args, **kwargs):
            subprocess.run(['uname', '-p'], check=True)
            if compile_during_restore:
                subprocess.run(['/resolved/compiler', '-shared', 'kernel.ll'], check=True)
            return result
        with patch('sys.argv', ['tune_gemm', '--restore', 'unused.json', '--require-cache-hit']), \
             patch.object(tune_gemm, 'Compiler', return_value=SimpleNamespace(identity={'compiler': '/resolved/compiler'})), \
             patch.object(tune_gemm, 'restore_tuning', side_effect=restore), \
             patch('subprocess.run') as run, redirect_stdout(io.StringIO()):
            if compile_during_restore:
                with self.assertRaisesRegex(AssertionError, 'unexpected compilation'): tune_gemm.main()
            else:
                tune_gemm.main()
            run.assert_called_once_with(['uname', '-p'], check=True)

    def test_os_feature_query_is_not_compilation(self):
        self.run_example(False)

    def test_compiler_invocation_is_rejected(self):
        self.run_example(True)


if __name__ == '__main__': unittest.main()
