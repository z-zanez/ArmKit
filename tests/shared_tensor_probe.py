"""Fresh-process consumer of shared-stage operators and the native Tensor runtime."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import numpy.testing
import torch
import torch.testing
from aks import OperatorBundle
from aks.torch import register_executable
from aks.torch_native import NativeTorchRuntime
from test_shared_tensor import inputs_for, reference

root = Path(sys.argv[1])
records = json.loads((root / 'cases.json').read_text())
torch.set_num_threads(1)
with patch('aks.runtime.Compiler.__init__', side_effect=AssertionError('compiler forbidden')), \
     patch('aks.runtime.Toolchain.discover', side_effect=AssertionError('discovery forbidden')), \
     patch('subprocess.run', side_effect=AssertionError('subprocess forbidden')):
    runtime = NativeTorchRuntime.load(root / 'runtime')
    for index, row in enumerate(records):
        bundle = OperatorBundle(root / row['bundle'])
        with bundle.create_pool() as pool:
            assert pool.compiler is None
            executable = bundle.load(pool=pool)
            op = register_executable('shared_fresh::op_' + str(index), executable,
                native_runtime=runtime, native_dispatch=True, native_grad_gate=True)
            arrays = inputs_for(executable.kernel)
            for iteration in range(2):
                tuple(arrays.values())[iteration % len(arrays)].neg_()
                result = op(*(arrays[n.attr('name')] for n in executable.kernel.inputs))[0]
                np.testing.assert_allclose(result.float().numpy(), reference(executable.kernel, arrays),
                                           rtol=2e-5, atol=2e-5)
        try: op(*(arrays[n.attr('name')] for n in executable.kernel.inputs))
        except RuntimeError as error: assert 'closed' in str(error)
        else: raise AssertionError('closed pool accepted')
print('SHARED_TENSOR_AOT_PASS', len(records))
