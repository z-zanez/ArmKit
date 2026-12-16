"""Independent output layouts must not disable another group's direct loads."""
import os
from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter


def graph(shape=(3,19,33), dtype='f32'):
    x=input_tensor('x',shape,dtype)
    return Kernel('mixed_output_axes', ((x.cast('f32')*.125).exp(),
                                      (x[...,:1].cast('f32')*.125).exp()))


class AffineGroupGuardTests(unittest.TestCase):
    def test_widening_transposed_storage_needs_no_packed_copy(self):
        for dtype in ('f16', 'bf16'):
            x = input_tensor('x', (3, 7, 21), dtype)
            kernel = Kernel('widen', x.transpose(0, 2, 1).cast('f32'))
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
            program = lower_sve(kernel, Schedule(matrix_engine='sve', tile=(1, 16, 1)), target)
            self.assertEqual(program.workspace_bytes, 0)
            self.assertFalse(program.preparations)
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                emitter().emit(program)

    def test_distinct_axes_use_distinct_guards(self):
        for bits in (128,384,512,2048):
            kernel=graph()
            target=Target('aarch64-linux-gnu',features=('sve',),sve_bits=bits)
            program=lower_sve(kernel,Schedule(matrix_engine='sve',tile=(1,bits//32,1)),target)
            self.assertEqual(sum(ins.op=='if' for ins in program.body),4)
            self.assertEqual(program.workspace_bytes,0)
            for emitter in (VectorCEmitter,VectorLLVMEmitter):emitter().emit(program)

    def test_equivalent_guards_share_one_branch(self):
        x=input_tensor('x',(3,1031))
        value=x.exp()
        for count in (1,2,19):
            kernel=Kernel('same_guard',tuple(value+i for i in range(count)))
            program=lower_sve(kernel,Schedule(matrix_engine='sve',tile=(1,16,1)),
                              Target('aarch64-linux-gnu',features=('sve',),sve_bits=512))
            self.assertEqual(sum(ins.op=='if' for ins in program.body),2)
            self.assertEqual(program.workspace_bytes,0)

    def test_empty_outputs_and_scalar_broadcasts(self):
        from aks.arm_codegen import VectorLLVMEmitter
        for shape in ((0,19,33),(3,0,33),(3,19,1)):
            program=lower_sve(graph(shape),Schedule(matrix_engine='sve',tile=(1,16,1)),
                              Target('aarch64-linux-gnu',features=('sve',),sve_bits=512))
            self.assertEqual(program.workspace_bytes,0)
            VectorLLVMEmitter().emit(program)

    def test_independent_inputs_with_matching_axes_share_guard(self):
        x,y=input_tensor('x',(7,19)),input_tensor('y',(7,19))
        kernel=Kernel('shared_axis_guard',(x.exp(),y.tanh()))
        program=lower_sve(kernel,Schedule(matrix_engine='sve',tile=(1,16,1)),
                          Target('aarch64-linux-gnu',features=('sve',),sve_bits=512))
        self.assertEqual(sum(ins.op=='if' for ins in program.body),2)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm worker')
class NativeAffineGroupGuardTests(unittest.TestCase):
    def test_types_layouts_replay_workspace_and_output_guards(self):
        from aks.runtime import Compiler
        from test_output_layout import destination
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'group-guards')
        for dtype,storage in (('f32','f4'),('f16','f2'),('i8','i1')):
            kernel=graph(dtype=dtype)
            raw=(np.arange(3*19*33).reshape(3,19,33)%13).astype(storage)
            for backend in ('c','llvm'):
                planned=compiler.plan(kernel,backend=backend,target=Target.host())
                schedule=replace(Schedule(**planned['schedule']),output_layout='strided',workspace_reuse=True)
                exe=compiler.build(kernel,backend=backend,schedule=schedule)
                for values in (raw,raw[...,::-1],np.ascontiguousarray(raw.swapaxes(-1,-2)).swapaxes(-1,-2)):
                    for mode in ('padded','reverse'):
                        allocations=[destination(n.shape,'f4',mode) for n in kernel.outputs]
                        outputs=[item[1] for item in allocations]
                        call=exe.prepare(x=values,outputs=outputs)
                        for _ in range(2):
                            call()
                            for (owner,got,touched),want in zip(allocations,kernel.interpret(x=values)):
                                np.testing.assert_allclose(got,want,rtol=4e-5,atol=4e-6)
                                np.testing.assert_array_equal(owner[~touched],93)

    def test_independent_input_strides_and_special_values(self):
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'independent-guards')
        x,y=input_tensor('x',(7,19)),input_tensor('y',(7,19))
        kernel=Kernel('independent_guards',(x.exp(),y.tanh()))
        a=np.resize(np.array([0.,-0.,-1.,2.,np.inf,-np.inf,np.nan],dtype='f4'),(7,19))
        b=np.linspace(-2,2,133,dtype='f4').reshape(7,19)
        for backend in ('c','llvm'):
            plan=compiler.plan(kernel,backend=backend,target=Target.host())
            exe=compiler.build(kernel,backend=backend,schedule=Schedule(**plan['schedule']))
            for left,right in ((a,b),(a,b[:,::-1]),(a[:,::-1],b),
                               (np.ascontiguousarray(a.T).T,np.ascontiguousarray(b.T).T)):
                for got,want in zip(exe(x=left,y=right),kernel.interpret(x=left,y=right)):
                    np.testing.assert_allclose(got,want,rtol=4e-5,atol=4e-6)
