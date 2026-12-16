import ctypes
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower
from aks.output_layout import validate_output_view
from aks.partition import partition
from aks.runtime import Executable, PreparedCall


def destination(shape, dtype, mode):
    count = int(np.prod(shape))
    storage = np.full(count * 3 + 32, 93, dtype=dtype)
    if mode == 'transpose' and len(shape) > 1:
        view = storage[16:16 + count].reshape(tuple(reversed(shape))).transpose(tuple(reversed(range(len(shape)))))
    else:
        step = 2 if mode == 'padded' else 1
        view = storage[16:16 + count * step:step].reshape(shape)
        if mode == 'reverse' and shape:
            view = view[(slice(None, None, -1),) * len(shape)]
    touched = np.zeros(storage.shape, bool)
    base = storage.ctypes.data
    for index in np.ndindex(shape):
        byte = view.ctypes.data - base + sum(i*s for i,s in zip(index,view.strides))
        touched[byte // view.itemsize] = True
    return storage, view, touched


class OutputLayoutTests(unittest.TestCase):
    def test_schedule_roundtrip_and_legacy_identity(self):
        self.assertNotIn('output_layout', Schedule().to_dict())
        self.assertNotIn('task_axis', Schedule().to_dict())
        schedule = Schedule(threads=3, task_axis=1, output_layout='strided')
        self.assertEqual(schedule, Schedule(**schedule.to_dict()))
        self.assertEqual(schedule.child_schedule(), Schedule(output_layout='strided'))
        for kw in ({'task_axis': True}, {'task_axis': -1}, {'task_axis': 1}, {'output_layout': 'unknown'}):
            with self.assertRaises(ValueError): Schedule(**kw)

    def test_layout_proof_accepts_slices_and_rejects_aliases(self):
        for shape in ((), (0, 3), (1, 7), (3, 5), (2, 3, 4)):
            for mode in ('plain', 'transpose', 'reverse', 'padded'):
                validate_output_view(destination(shape, 'f4', mode)[1])
        storage = np.zeros(32, 'f4')
        for shape, strides in (((3, 5),(4,4)), ((4,),(0,)), ((3,),(2,)), ((3,),((1 << 62),))):
            array = np.lib.stride_tricks.as_strided(storage, shape, strides)
            with self.assertRaises(ValueError): validate_output_view(array)
        storage.flags.writeable = False
        with self.assertRaises(ValueError): validate_output_view(storage)

    def test_descriptors_append_outputs_only_for_abi3(self):
        x = np.ones((3,5),'f4')
        y = np.zeros((5,3),'f4').T
        for abi in (2,3):
            exe = SimpleNamespace(metadata={'metadata':{'abi':abi}})
            call = PreparedCall(exe, [x], [y], np.empty(0,'f4'))
            self.assertEqual(list(call._strides), [5,1] + ([1,3] if abi == 3 else []))

    def test_runtime_preserves_default_contract_and_checks_strided_views(self):
        x = input_tensor('x',(3,5))
        for abi in (2,3):
            exe = Executable.__new__(Executable)
            exe._resolver = None
            exe.kernel, exe.workspace_bytes = Kernel('views',x+1), 0
            exe.metadata = {'metadata':{'abi':abi}}
            values = np.ones((3,5),'f4')
            output = np.zeros((5,3),'f4').T
            if abi == 2:
                with self.assertRaises(ValueError): exe._prepare_buffers({'x':values},[output],None)
            else:
                self.assertIs(exe._prepare_buffers({'x':values},[output],None)[1][0],output)
                overlap = np.lib.stride_tricks.as_strided(output,(3,5),(0,4))
                with self.assertRaises(ValueError): exe._prepare_buffers({'x':values},[overlap],None)

    def test_shared_lowering_all_engines_and_dtypes(self):
        from aks.arm import lower_sme, lower_sve
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter, VectorCEmitter, VectorLLVMEmitter
        target = Target('aarch64-linux-gnu', features=('sme','sve','sve2','sme-f32f32'), sve_bits=512, sme_bits=512)
        for dtype in ('f32','f64','f16','bf16','i8','u8','i32','bool'):
            x = input_tensor('x',(3,19),dtype)
            kernel = Kernel('typed_views', x)
            program = lower(kernel, Schedule(output_layout='strided'))
            self.assertEqual(program.stride_count,4)
            for emitter in (CEmitter,LLVMEmitter): self.assertIn('aks_kernel',emitter().emit(program))
            if dtype != 'f64':
                program = lower_sve(kernel,Schedule(matrix_engine='sve',tile=(1,16,1),output_layout='strided'),target)
                self.assertEqual(program.stride_count,4)
                for emitter in (VectorCEmitter,VectorLLVMEmitter): self.assertIn('aks_kernel',emitter().emit(program))
        a,b = input_tensor('a',(3,7)),input_tensor('b',(7,19))
        program = lower_sme(Kernel('matrix_views',a@b),Schedule(matrix_engine='sme',output_layout='strided'),target)
        self.assertEqual(program.stride_count,6)
        for emitter in (ArmCEmitter,ArmLLVMEmitter): self.assertIn('aks_kernel',emitter().emit(program))

    def test_axis_partition_semantics_views_and_reduction(self):
        x = input_tensor('x',(3,5,7))
        values = np.arange(105,dtype='f4').reshape(3,5,7)
        for axis in (0,1,2):
            graph = Kernel('axes',(x+1,x*2))
            plan = partition(graph,Schedule(threads=2,task_axis=axis,task_rows=2))
            outputs = [np.zeros_like(values),np.zeros_like(values)]
            for task in plan.tasks:
                for out,value in zip(outputs,task.kernel.interpret(**task.bind({'x':values}))):
                    plan.output_view(out,task)[...] = value
            for actual,expected in zip(outputs,graph.interpret(x=values)):
                np.testing.assert_array_equal(actual,expected)
        graph = Kernel('column_reduction',x.sum(0))
        plan = partition(graph,Schedule(threads=2,task_axis=1,task_rows=2))
        output = np.zeros((5,7),'f4')
        for task in plan.tasks:
            plan.output_view(output,task)[...] = task.kernel.interpret(**task.bind({'x':values}))[0]
        np.testing.assert_array_equal(output,values.sum(0))
        with self.assertRaises(ValueError): partition(graph,Schedule(threads=2,task_axis=2))
        with self.assertRaises(NotImplementedError):
            partition(Kernel('scan',x.cumsum(2)),Schedule(threads=2,task_axis=2))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1','scheduled native job required')
class NativeOutputLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS',cls.temp.name))/'output-layout'
        cls.compiler = Compiler(cache_dir=cls.root/'kernels')
        cls.records = []

    @classmethod
    def tearDownClass(cls):
        cls.root.mkdir(parents=True,exist_ok=True)
        (cls.root/'cases.json').write_text(json.dumps(cls.records,indent=2))
        cls.temp.cleanup()

    def verify(self,exe,inputs,mode,expected=None):
        expected = exe.kernel.interpret(**inputs) if expected is None else expected
        buffers = [destination(n.shape,n.dtype.numpy_name,mode) for n in exe.kernel.outputs]
        outputs = tuple(b[1] for b in buffers)
        before = {k:v.tobytes() for k,v in inputs.items()}
        call = exe.prepare(**inputs,outputs=outputs)
        for replay in range(2):
            actual = call()
            for value,ref,(storage,view,touched) in zip(actual,expected,buffers):
                self.assertIs(value,view)
                np.testing.assert_allclose(value.astype('f8'),np.asarray(ref).astype('f8'),rtol=4e-5,atol=4e-5)
                np.testing.assert_array_equal(storage[~touched],np.array(93,dtype=storage.dtype))
            self.assertEqual(before,{k:v.tobytes() for k,v in inputs.items()})
        self.records.append(dict(kernel=exe.kernel.name,mode=mode,metadata=exe.metadata,passed=True))
        return outputs

    def test_typed_serial_views_native_entry_and_aot(self):
        from aks import bfloat16_dtype, export_bundle, OperatorBundle
        types = dict(f32='f4',f64='f8',f16='f2',bf16=bfloat16_dtype(),i8='i1',u8='u1',i32='i4',bool='?')
        target = Target.host()
        for backend in ('c','llvm'):
            for dtype,numpy_dtype in types.items():
                x = input_tensor('x',(3,19),dtype)
                values = (np.arange(57).reshape(3,19)%7).astype(numpy_dtype)[:,::-1]
                graph = Kernel('serial_'+dtype,x)
                engines = ('scalar',) if dtype == 'f64' else ('scalar','sve')
                for engine in engines:
                    schedule = Schedule(output_layout='strided',matrix_engine=engine,
                        tile=(1,target.sve_bits//32,1) if engine=='sve' else (16,32,32))
                    exe = self.compiler.build(graph,backend=backend,schedule=schedule)
                    for mode in ('plain','transpose','reverse','padded'):
                        self.verify(exe,{'x':values},mode)
                    native = exe.native(self.compiler)
                    storage,out,touched = destination((3,19),numpy_dtype,'transpose')
                    native(x=values,outputs=(out,))
                    np.testing.assert_array_equal(out,values)
                    np.testing.assert_array_equal(storage[~touched],np.array(93,dtype=storage.dtype))
                    bad = np.lib.stride_tricks.as_strided(out,(3,19),(0,out.itemsize))
                    with self.assertRaises(ValueError): native(x=values,outputs=(bad,))
                    path = self.root/f'bundle-{dtype}-{engine}-{backend}'
                    export_bundle(exe,path)
                    self.verify(OperatorBundle(path).load(),{'x':values},'reverse')

    def test_special_values_and_changing_output_views(self):
        from aks import bfloat16_dtype
        target=Target.host()
        for backend in ('c','llvm'):
            for dtype,npdtype in (('f32','f4'),('f16','f2'),('bf16',bfloat16_dtype())):
                x=input_tensor('x',(2,19),dtype)
                values=np.resize(np.array([0.,-0.,np.nan,np.inf,-np.inf,1.5,-2.],dtype=npdtype),(2,19))
                exe=self.compiler.build(Kernel('special_'+dtype,x),backend=backend,
                    schedule=Schedule(matrix_engine='sve',tile=(1,target.sve_bits//32,1),output_layout='strided'))
                for mode in ('plain','transpose','reverse','padded'):
                    output=self.verify(exe,{'x':values},mode)[0]
                    np.testing.assert_array_equal(np.signbit(output[values==0]),np.signbit(values[values==0]))

    def test_half_and_group_scaled_column_tasks(self):
        from aks import bfloat16_dtype, block_scaled_matmul
        from aks.pool import NativePool
        with NativePool(2,compiler=self.compiler) as pool:
            for backend in ('c','llvm'):
                for dtype,npdtype in (('f16','f2'),('bf16',bfloat16_dtype()),('i8','i1')):
                    a,b=input_tensor('a',(19,13),dtype),input_tensor('b',(13,37),dtype)
                    inputs=dict(a=(np.arange(247).reshape(19,13)%5).astype(npdtype),
                                b=(np.arange(481).reshape(13,37)%3).astype(npdtype))
                    if dtype=='i8':
                        sa,sb=input_tensor('sa',(5,4)),input_tensor('sb',(4,13))
                        inputs.update(sa=np.full((5,4),.25,'f4'),sb=np.full((4,13),.5,'f4'))
                        output=block_scaled_matmul(a,b,sa,sb,block=(4,3,4))
                    else: output=a@b
                    graph=Kernel('low_precision_columns_'+dtype,output)
                    schedule=Schedule(threads=2,task_axis=1,task_rows=6,output_layout='strided',matrix_engine='sme',
                        **({'bf16_mode':'sme-standard'} if dtype=='bf16' else {}))
                    exe=self.compiler.build(graph,backend=backend,schedule=schedule,pool=pool)
                    expected=inputs['a'].astype('f4')@inputs['b'].astype('f4')
                    if dtype=='i8': expected*=.125
                    for mode in ('transpose','reverse'): self.verify(exe,inputs,mode,expected=(expected,))

    def test_parallel_columns_sme_and_aot(self):
        from aks import export_bundle, OperatorBundle
        from aks.pool import NativePool
        with NativePool(2,compiler=self.compiler) as pool:
            for backend in ('c','llvm'):
                for dtype,npdtype in (('f32','f4'),('i8','i1')):
                    a,b = input_tensor('a',(19,13),dtype),input_tensor('b',(13,37),dtype)
                    inputs = dict(a=(np.arange(247).reshape(19,13)%7).astype(npdtype),
                                  b=(np.arange(481).reshape(13,37)%5).astype(npdtype))
                    graph = Kernel('column_matrix_'+dtype,a@b)
                    for layout in ('contiguous','strided'):
                        schedule = Schedule(threads=2,task_axis=1,task_rows=16,matrix_engine='sme',output_layout=layout)
                        exe = self.compiler.build(graph,backend=backend,schedule=schedule,pool=pool)
                        for mode in (('plain','transpose','padded','reverse') if layout=='strided' else ('plain',)):
                            self.verify(exe,inputs,mode)
                        launch = exe.prepare_launch(**inputs,buffer_checks='native',dispatch='native')
                        np.testing.assert_allclose(launch()[0],graph.interpret(**inputs)[0])
                        path=self.root/f'parallel-{backend}-{dtype}-{layout}'
                        export_bundle(exe,path)
                        loaded=OperatorBundle(path).load(pool=pool)
                        self.verify(loaded,inputs,'reverse' if layout=='strided' else 'plain')

    def test_scalar_empty_multiple_outputs_and_replay_guard(self):
        for backend in ('c','llvm'):
            for shape in ((),(0,3),(2,3,4)):
                x=input_tensor('x',shape)
                graph=Kernel('edge_outputs',(x+1,x*2))
                values=np.ones(shape,'f4')
                exe=self.compiler.build(graph,backend=backend,schedule=Schedule(output_layout='strided'))
                for mode in ('plain','transpose','reverse','padded'): self.verify(exe,{'x':values},mode)
            x=input_tensor('x',(3,5))
            exe=self.compiler.build(Kernel('inplace',x*2),backend=backend,schedule=Schedule(output_layout='strided'))
            view=np.ones((5,3),'f4').T
            prepared=exe.prepare(x=view,outputs=(view,))
            prepared()
            np.testing.assert_array_equal(view,2)
            view.flags.writeable=False
            with self.assertRaises(ValueError): prepared()

    def test_standalone_c_and_cpp_callers(self):
        import subprocess
        from aks import export_bundle
        x=input_tensor('x',(3,19))
        for backend in ('c','llvm'):
            exe=self.compiler.build(Kernel('standalone',x*2),backend=backend,
                schedule=Schedule(output_layout='strided'))
            path=self.root/f'standalone-{backend}'
            export_bundle(exe,path)
            manifest=json.loads((path/'manifest.json').read_text())
            self.assertEqual(manifest['kernel_abi'],3)
            library=path/next(iter(manifest['libraries'].values()))['library']
            for language in ('c','c++'):
                app=self.root/f'caller-{backend}-{language}'
                subprocess.run([self.compiler.identity['compiler'],*self.compiler.toolchain.flags,
                    '-x',language,str(Path(__file__).with_name('output_layout_probe.c')),
                    '-I',str(path/'include'),'-ldl','-o',str(app)],check=True,capture_output=True,text=True)
                result=subprocess.run([str(app),str(library)],check=True,capture_output=True,text=True,
                    env={**os.environ,'PYTHONPATH':'','AKS_CC':'/missing-compiler'})
                self.assertIn('ABI3_STANDALONE_PASS',result.stdout)


@unittest.skipUnless(os.environ.get('AKS_TORCH_TESTS') == '1','scheduled Torch validation required')
class TorchOutputLayoutTests(unittest.TestCase):
    def test_serial_parallel_strides_and_registered_entry(self):
        import torch
        from aks import export_bundle, OperatorBundle
        from aks.runtime import Compiler
        from aks.pool import NativePool
        from aks.torch_native import NativeTorchRuntime
        from aks.torch import register_executable
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(os.environ.get('AKS_TEST_ARTIFACTS',temporary))/'output-layout-torch'
            compiler=Compiler(cache_dir=root/'kernels')
            runtime=NativeTorchRuntime(compiler=compiler)
            x=input_tensor('x',(3,5,19))
            graph=Kernel('tensor_axis',(x*2,x+1))
            values=torch.arange(285,dtype=torch.float32).reshape(19,5,3).permute(2,1,0)
            with NativePool(2,compiler=compiler) as pool:
                for backend in ('c','llvm'):
                    for axis in (None,0,1,2):
                        schedule=Schedule(matrix_engine='sve',tile=(1,Target.host().sve_bits//32,1),
                            output_layout='strided',threads=1 if axis is None else 2,
                            task_axis=axis or 0,task_rows=0 if axis is None else 3)
                        exe=compiler.build(graph,backend=backend,schedule=schedule,pool=None if axis is None else pool)
                        entry=runtime.bind(exe)
                        scratch=torch.empty(exe.workspace_bytes,dtype=torch.uint8)
                        for _ in range(2):
                            outputs=entry((values,),scratch)
                            torch.testing.assert_close(outputs[0],values*2)
                            torch.testing.assert_close(outputs[1],values+1)
                        op=register_executable(f'aks_layout::view_{backend}_{axis}',exe,native_runtime=runtime)
                        torch.testing.assert_close(op(values)[0],values*2)
                        path=root/f'bundle-{backend}-{axis}'
                        export_bundle(exe,path)
                        loaded=OperatorBundle(path).load(pool=None if axis is None else pool)
                        torch.testing.assert_close(runtime.bind(loaded)((values,),scratch)[1],values+1)


if __name__ == '__main__': unittest.main()
