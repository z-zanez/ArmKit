"""Raw tensor operands keep ABI bindings through region snapshots and packing."""
import os
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel, Schedule, for_loop, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.runtime import Compiler
from aks.testing import guarded_copy, guarded_empty
from test_auto_schedule import TARGET


def graph(derived=False):
    a, b = input_tensor('a', (17,19)), input_tensor('b', (19,23))
    count = input_tensor('count', (), 'i32')
    first = ((a + .125) if derived else a) @ b
    result = for_loop(count, first, lambda i,s: s * .9 + i.cast('f32') * .01)
    return Kernel('input_snapshot', (result, first))


SCHEDULE = Schedule(matrix_engine='sme', tile=(16,32,32))


class InputSnapshotEmissionTests(unittest.TestCase):
    def test_raw_and_derived_operand_bindings(self):
        from llvmlite import binding
        for derived in (False,True):
            program = lower_sme(graph(derived),SCHEDULE,TARGET)
            self.assertEqual(len(program.kernel.inputs),3)
            self.assertEqual(program.stride_count,4)
            self.assertIn('arg_input_0',ArmCEmitter().emit(program))
            binding.parse_assembly(ArmLLVMEmitter().emit(program)).verify()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1','scheduled LX2 required')
class NativeInputSnapshotTests(unittest.TestCase):
    def test_strided_inputs_tails_empty_loop_and_retained_initial(self):
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'snapshot-cache')
        rng = np.random.default_rng(3062)
        for backend in ('c','llvm'):
            for derived in (False,True):
                executable = compiler.build(graph(derived),backend=backend,schedule=SCHEDULE)
                for layout in ('contiguous','transposed','reversed'):
                    physical = ((19,17),(23,19)) if layout == 'transposed' else ((17,19),(19,23))
                    guards = [guarded_copy(rng.normal(0,.2,s).astype('f4')) for s in physical]
                    arrays = [g.array.T if layout == 'transposed' else
                              g.array[::-1,::-1] if layout == 'reversed' else g.array for g in guards]
                    output = [guarded_empty((17,23),'f4') for _ in range(2)]
                    workspace = guarded_empty(executable.workspace_bytes,'u1')
                    count = np.array(0,'i4')
                    call = executable.prepare(a=arrays[0],b=arrays[1],count=count,
                        outputs=tuple(g.array for g in output),workspace=workspace.array)
                    for steps in (-1,0,1,5):
                        count[...] = steps
                        for replay in range(2):
                            for guard in guards: guard.array[...] = rng.normal(0,.2,guard.array.shape)
                            call()
                            left = arrays[0] + np.float32(.125) if derived else arrays[0]
                            first = left.astype('f8') @ arrays[1].astype('f8')
                            wanted = first.copy()
                            for i in range(max(0,steps)): wanted = wanted * .9 + i * .01
                            for actual,reference in zip(output,(wanted,first)):
                                error = np.linalg.norm(actual.array.astype('f8')-reference) / np.linalg.norm(reference)
                                self.assertLess(error,3e-6,(backend,derived,layout,steps,error))
                            for guard in (*guards,*output,workspace): guard.check()


if __name__ == '__main__':
    unittest.main()
