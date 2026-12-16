"""SVE integer reductions and Boolean/numeric casts share language semantics."""
import os
import unittest
import numpy as np

from aks import DType,Kernel,Schedule,Target,input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter,VectorLLVMEmitter
from aks.lowering import lower
from test_atomic_memory import CC,HAVE_LLVM,host_function
from test_source_memory import invoke_program


TARGET = Target('aarch64-linux-gnu',features=('sve',),sve_bits=512)
SCHEDULE = Schedule(matrix_engine='sve',tile=(2,32,1))


def reduction_case(shape,dtype,axis,keepdims=False):
    x = input_tensor('x',shape,dtype)
    graph = Kernel('integers',(x.sum(axis,keepdims),x.max(axis,keepdims),x.min(axis,keepdims)))
    values = (np.arange(int(np.prod(shape)),dtype='i8')*1987639-2713).reshape(shape).astype(DType(dtype).numpy_name)
    if values.size and dtype == 'i32':
        values.flat[:min(values.size,3)] = [2147483647,-2147483648,2147483647][:min(values.size,3)]
    limits = np.iinfo(values.dtype)
    expected = (values.sum(axis,keepdims=keepdims,dtype='i8').astype('i4'),
                values.max(axis,keepdims=keepdims,initial=limits.min),
                values.min(axis,keepdims=keepdims,initial=limits.max))
    return graph,dict(x=values),expected


def conversion_cases(*,include_f16=True):
    for dtype in ('f16','bf16','f32','i8','u8','i32'):
        if dtype == 'f16' and not include_f16: continue
        raw = [-2,-1,0,1,2] if dtype != 'u8' else [255,128,0,1,2]
        if DType(dtype).floating: raw += [np.nan,np.inf,-np.inf,-0.0]
        values = np.resize(np.array(raw,dtype=DType(dtype).numpy_name),(3,19))[:,::-1]
        x = input_tensor('x',values.shape,dtype)
        outputs = (x.cast('bool'),x.cast('bool').cast('f32'),x.cast('bool').cast('i32'))
        wanted = values.astype(bool)
        yield Kernel('truth',outputs),dict(x=values),(wanted,wanted.astype('f4'),wanted.astype('i4'))
    values = np.resize(np.array([0,2,128,255,1],dtype='u1'),(3,19)).view(bool)[:,::-1]
    x = input_tensor('x',values.shape,'bool')
    types = ('f16','bf16','f32','i8','u8','i32') if include_f16 else ('bf16','f32','i8','u8','i32')
    canonical = values.view('u1') != 0
    yield Kernel('numeric',tuple(x.cast(t) for t in types)),dict(x=values),tuple(canonical.astype(DType(t).numpy_name) for t in types)


class IntegerReductionTests(unittest.TestCase):
    def test_streaming_dot_retains_independent_full_vector_accumulators(self):
        from aks.vector_phases import walk
        a, b = [input_tensor(k, (151,), 'i32') for k in ('a', 'b')]
        p = lower_sve(Kernel('dot', (a*b).sum(0)), SCHEDULE, TARGET)
        groups = [i for i in walk(p.body) if i.op == 'reduce_group']
        self.assertTrue(any(len(i.attrs['accs']) == 4 for i in groups))
        self.assertEqual(p.workspace_bytes, 0)
        self.assertIn('svmla_s32_m', VectorCEmitter().emit(p))
        self.assertIn('llvm.aarch64.sve.mla.', VectorLLVMEmitter().emit(p))

    def test_aarch64_assembly(self):
        from llvmlite import binding
        binding.initialize_all_targets()
        binding.initialize_all_asmprinters()
        graph,_,_ = reduction_case((3,35),'i32',1)
        program = lower_sve(graph,SCHEDULE,TARGET)
        module = binding.parse_assembly(VectorLLVMEmitter().emit(program))
        module.verify()
        machine = binding.Target.from_triple('aarch64-linux-gnu').create_target_machine(features='+sve')
        assembly = machine.emit_assembly(module)
        for instruction in ('saddv','smaxv','sminv'):
            self.assertIn(instruction,assembly)

    def test_independent_oracles_and_emitters(self):
        from llvmlite import binding
        for dtype in ('i8','u8','i32'):
            for shape in ((3,35),(0,19),(3,0),(2,3,17)):
                for axis in range(len(shape)):
                    graph,arrays,expected = reduction_case(shape,dtype,axis,keepdims=True)
                    for actual,wanted in zip(graph.interpret(**arrays),expected):
                        np.testing.assert_array_equal(actual,wanted)
                    program = lower_sve(graph,SCHEDULE,TARGET)
                    c,ir = VectorCEmitter().emit(program),VectorLLVMEmitter().emit(program)
                    binding.parse_assembly(ir).verify()
                    if arrays['x'].size:
                        if axis == len(shape)-1:
                            self.assertIn('svaddv_s32',c)
                            self.assertIn('saddv.nxv4i32',ir)
                            self.assertIn('svmaxv_s32',c)
                            self.assertIn('svminv_s32',c)
                        else:
                            self.assertIn('svadd_s32',c)
                            self.assertIn('svaddv_s32',c)

    def test_predicate_cast_codegen_and_oracles(self):
        from llvmlite import binding
        for graph,arrays,expected in conversion_cases():
            for actual,wanted in zip(graph.interpret(**arrays),expected):
                np.testing.assert_array_equal(actual,wanted)
            program = lower_sve(graph,SCHEDULE,TARGET)
            c,ir = VectorCEmitter().emit(program),VectorLLVMEmitter().emit(program)
            binding.parse_assembly(ir).verify()
            self.assertIn('svsel_s32',c)
            self.assertIn('zext <vscale x 4 x i1>',ir)


class ExecutionChecks:
    def test_scalar_oracles_and_views(self):
        cases = [reduction_case(shape,dtype,axis) for dtype in ('i8','u8','i32')
                 for shape,axis in (((3,35),0),((3,35),1),((0,19),0),((3,0),1))]
        cases += list(conversion_cases(include_f16=False))
        self.check_cases(cases)

    def test_fp16_conversion_execution(self):
        if os.environ.get('AKS_NATIVE_TESTS') != '1':
            self.skipTest('host fixtures lack FP16 C/runtime helpers; scheduled Arm covers these cases')
        self.check_cases([case for case in conversion_cases() if any(n.dtype == DType.F16 for n in case[0].semantic_nodes)])

    def check_cases(self,cases):
        for graph,arrays,expected in cases:
            arrays = {n:np.ascontiguousarray(a[...,::-1])[...,::-1] for n,a in arrays.items()}
            program = lower(graph)
            with host_function(program,self.backend) as fn:
                fn.workspace_owner = np.empty((program.workspace_bytes+7)//8,'f8')
                status,actual = invoke_program(fn,graph,arrays)
                self.assertEqual(status,0)
                for actual,wanted in zip(actual,expected): np.testing.assert_array_equal(actual,wanted)


@unittest.skipUnless(CC,'host C compiler required')
class IntegerReductionCTests(ExecutionChecks,unittest.TestCase):
    backend = 'c'


@unittest.skipUnless(HAVE_LLVM,'host LLVM runtime required')
class IntegerReductionLLVMTests(ExecutionChecks,unittest.TestCase):
    backend = 'llvm'


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1','scheduled SVE execution required')
class NativeIntegerReductionTests(unittest.TestCase):
    def test_all_types_axes_views_tails_and_guards(self):
        from aks.runtime import Compiler
        compiler,target = Compiler(),Target.host()
        cases = [reduction_case(shape,dtype,axis,keepdims=True) for dtype in ('i8','u8','i32')
                 for shape in ((3,35),(0,19),(3,0),(2,3,17)) for axis in range(len(shape))]
        cases += list(conversion_cases())
        for graph,arrays,expected in cases:
            arrays = {n:np.ascontiguousarray(a[...,::-1])[...,::-1] for n,a in arrays.items()}
            for backend in ('c','llvm'):
                exe = compiler.build(graph,backend=backend,schedule=Schedule(matrix_engine='sve',tile=(2,target.sve_bits//16,1)))
                workspace = np.full(exe.workspace_bytes+128,165,'u1')
                guards = [np.full(int(np.prod(n.shape))+32,1,n.dtype.numpy_name) for n in graph.outputs]
                outputs = tuple(g[16:-16].reshape(n.shape) for n,g in zip(graph.outputs,guards))
                actual = exe(**arrays,outputs=outputs,workspace=workspace[64:-64])
                for actual,wanted in zip(actual,expected): np.testing.assert_array_equal(actual,wanted)
                for guard in guards:
                    np.testing.assert_array_equal(guard[:16],1)
                    np.testing.assert_array_equal(guard[-16:],1)
                np.testing.assert_array_equal(workspace[:64],165)
                np.testing.assert_array_equal(workspace[-64:],165)


if __name__ == '__main__': unittest.main()
