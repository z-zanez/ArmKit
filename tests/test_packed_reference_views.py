import json, os, unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import nullcontext, ExitStack
import numpy as np
from aks import Schedule,input_tensor,kernel,select,export_bundle,OperatorBundle,jit,Buffer,Tile,load_block,store_block,program_id
from types import SimpleNamespace
from aks.runtime import Compiler
from aks.packed_reference_words import _mask_scalars, _physical_read
from aks.source_memory import buffer_input
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter,ArmLLVMEmitter
from aks.atomic_memory import _walk
from aks.testing import guarded_copy,guarded_empty
from test_auto_schedule import TARGET
from test_narrow_reference_gather import product

def previous():
    return patch('aks.packed_reference_words._physical_read',return_value=None)

def operand(name,shape,dtype,kind):
    m,n=shape
    if kind=='plain':
        return buffer_input(name,shape,dtype)
    if kind=='stride':
        root=buffer_input(name,(m+2,2*n+3),dtype)
        return root[1:1+m,1:1+2*n:2]
    root=buffer_input(name,(m+2,n+3),dtype)
    view=root[1:1+m,1:1+n]
    return view[:,::-1] if kind=='reverse' else view

def graph(dtype,kind,transposed=True,overwrite=False):
    a=operand('a',(17,33),dtype,kind)
    b=operand('b',(19,33) if transposed else (33,19),dtype,kind)
    return kernel(product).trace(a,b,buffer_input('out',(17,19)),
        input_tensor('count',(),'i32'),input_tensor('offset',(),'i32'),
        transpose=transposed,overwrite=overwrite)

def schedule(dtype):
    return Schedule(matrix_engine='sme',tile=(16,32,32),workspace_reuse=True,
        bf16_mode='sme-standard' if dtype=='bf16' else 'strict')

class PackedReferenceViewTests(unittest.TestCase):
    def test_views_and_controls(self):
        from llvmlite import binding
        rows=[]
        for dtype in ('f16','bf16'):
            for kind in ('plain','offset','stride','reverse'):
                for transposed in (False,True):
                    g=graph(dtype,kind,transposed);s=schedule(dtype)
                    with previous():old=lower_sme(g,s,TARGET)
                    new=lower_sme(g,s,TARGET)
                    old_text=ArmLLVMEmitter().emit(old);new_text=ArmLLVMEmitter().emit(new)
                    binding.parse_assembly(new_text).verify();ArmCEmitter().emit(new)
                    pairs=sum(bool(i.attrs.get('packed_pair')) for i in _walk(new.body))
                    rows.append(dict(dtype=dtype,kind=kind,transposed=transposed,
                        changed=old_text!=new_text,pairs=pairs))
                    self.assertEqual(old.workspace_bytes,new.workspace_bytes)
                    if kind=='offset':
                        self.assertNotEqual(old_text,new_text);self.assertGreater(pairs,0)
                    else:
                        self.assertEqual(old_text,new_text)
        print('VIEW_SOURCE_ROWS '+json.dumps(rows),flush=True)

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class NativePackedReferenceViewTests(unittest.TestCase):
    def test_snapshot_bits_bounds_and_tails(self):
        from aks.runtime import Compiler
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'cache')
        rng=np.random.default_rng(26111001)
        for dtype in ('f16','bf16'):
            import ml_dtypes
            scalar=np.float16 if dtype=='f16' else ml_dtypes.bfloat16
            for backend in ('c','llvm'):
                for transposed in (False,True):
                    for overwrite in (False,True):
                        g=graph(dtype,'offset',transposed,overwrite)
                        executables=[]
                        for enabled in (False,True):
                            with nullcontext() if enabled else previous():
                                executables.append(compiler.build(g,backend=backend,
                                    schedule=schedule(dtype)).native(compiler))
                        a=guarded_copy(rng.normal(0,.2,(19,36)).astype(scalar))
                        b=guarded_copy(rng.normal(0,.2,(21,36) if transposed else (35,22)).astype(scalar))
                        out=guarded_empty((17,19),'f4')
                        scratch=[guarded_empty(e.workspace_bytes,'u1') for e in executables]
                        initial=a.array.copy()
                        for special in (False,True):
                            if special:
                                initial[1,1:9]=np.array([0.,-0.,np.inf,-np.inf,np.nan,1e-7,-1e-7,128.],dtype=scalar)
                            for count,offset in ((0,0),(1,-1),(1,0),(2,2),(1,17)):
                                values=[]
                                for exe,w in zip(executables,scratch):
                                    a.array[:]=initial;out.array.fill(-7)
                                    exe(a=a.array,b=b.array,out=out.array,count=np.array(count,'i4'),
                                        offset=np.array(offset,'i4'),workspace=w.array)
                                    values.append((out.array.copy(),a.array.view('u2').copy()))
                                    for item in (a,b,out,w):item.check()
                                np.testing.assert_array_equal(values[0][0],values[1][0])
                                finite=np.isfinite(values[0][0])
                                np.testing.assert_array_equal(values[0][0][finite].view('u4'),values[1][0][finite].view('u4'))
                                np.testing.assert_array_equal(values[0][1],values[1][1])
        print('VIEW_NATIVE_PASS',flush=True)


class ProofTests(unittest.TestCase):
    def test_mask_scalars_are_unconditionally_evaluated(self):
        x=input_tensor('x',(),'i32');y=input_tensor('y',(),'i32')
        guard=input_tensor('guard',(),'bool')
        driver=SimpleNamespace(materialized={},region_values={},kernel=SimpleNamespace(inputs=(x,y,guard)),
            completed_capture_effect=lambda _:False)
        self.assertEqual(set(_mask_scalars(driver,(x>=0)&(x<17))),{x})
        self.assertEqual(set(_mask_scalars(driver,select(guard,x,y)>=0)),set())
        driver.materialized[x]=object()
        self.assertEqual(set(_mask_scalars(driver,x>=0)),set())

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class NativeViewStatusTests(unittest.TestCase):
    def test_raw_status_and_export(self):
        root=Path(os.environ['AKS_TEST_ARTIFACTS']);root.mkdir(exist_ok=True,parents=True)
        compiler=Compiler(cache_dir=root/'cache');rng=np.random.default_rng(26111011)
        for backend in ('c','llvm'):
            g=graph('f16','offset',True)
            with previous():old=compiler.build(g,backend=backend,schedule=schedule('f16'))
            new=compiler.build(g,backend=backend,schedule=schedule('f16'))
            destination=root/backend;export_bundle(new,destination)
            with patch.object(Compiler,'build',side_effect=AssertionError('export recompilation')):
                replay=OperatorBundle(destination).load()
            a=rng.normal(0,.2,(19,36)).astype('f2');b=rng.normal(0,.2,(21,36)).astype('f2')
            out=np.empty((17,19),'f4');count=np.array(1,'i4');offset=np.array(0,'i4')
            inputs=dict(a=a,b=b,out=out,count=count,offset=offset)
            calls=[e.prepare(**inputs) for e in (old,new,replay)]
            for name in ('a','b'):
                slot=next(i for i,n in enumerate(g.inputs) if n.attr('name')==name)
                for trips,shift in ((0,0),(1,0),(1,1000)):
                    count[...]=trips;offset[...]=shift;statuses=[]
                    for exe,call in zip((old,new,replay),calls):
                        saved=call._inputs[slot];call._inputs[slot]=None
                        try:
                            statuses.append(exe._call(call._inputs,call._outputs,call._strides,call._workspace_pointer))
                        finally:
                            call._inputs[slot]=saved
                    self.assertEqual(statuses,[statuses[0]]*3,(backend,name,trips,shift,statuses))
            count[...]=1;offset[...]=0;values=[]
            for call in calls:
                out.fill(np.nan);call();values.append(out.copy())
            for value in values[1:]:
                np.testing.assert_array_equal(value.view('u4'),values[0].view('u4'))
            np.testing.assert_allclose(values[0],a[1:18,1:34].astype('f8')@b[1:20,1:34].astype('f8').T,rtol=5e-5,atol=5e-5)
        print('VIEW_STATUS_EXPORT_PASS',flush=True)

def make_operand(name,shape,dtype,kind):
    m,n=shape
    if kind=='swapped':
        root=buffer_input(name,(n+2,m+3),dtype)
        return root[1:1+n,1:1+m].T
    root=buffer_input(name,(1,n+3),dtype)
    return root[:,1:1+n].broadcast_to((m,n))

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class NativeViewCompositionTests(unittest.TestCase):
    def test_composition_bits_and_numerical_reference(self):
        import ml_dtypes
        root=Path(os.environ['AKS_TEST_ARTIFACTS']);compiler=Compiler(cache_dir=root/'cache')
        rng=np.random.default_rng(26111018);records=[]
        for dtype in ('f16','bf16'):
            scalar=np.float16 if dtype=='f16' else ml_dtypes.bfloat16
            for kind in ('swapped','broadcast'):
                for transposed in (False,True):
                    a=make_operand('a',(18,35),dtype,kind)
                    b=make_operand('b',(20,35) if transposed else (35,20),dtype,kind)
                    g=kernel(product).trace(a,b,buffer_input('out',(18,20)),
                        input_tensor('count',(),'i32'),input_tensor('offset',(),'i32'),transpose=transposed)
                    inputs={}
                    for node in g.inputs:
                        name=node.attr('name')
                        if name in ('a','b'):
                            inputs[name]=rng.normal(0,.2,node.shape).astype(scalar)
                    av=inputs['a'][1:-1,1:-2].T if kind=='swapped' else np.broadcast_to(inputs['a'][:,1:-2],(18,35))
                    bshape=(20,35) if transposed else (35,20)
                    bv=inputs['b'][1:-1,1:-2].T if kind=='swapped' else np.broadcast_to(inputs['b'][:,1:-2],bshape)
                    expected=av.astype('f8')@(bv.astype('f8').T if transposed else bv.astype('f8'))
                    inputs.update(out=np.empty((18,20),'f4'),count=np.array(1,'i4'),offset=np.array(0,'i4'))
                    for backend in ('c','llvm'):
                        with previous():old=compiler.build(g,backend=backend,schedule=schedule(dtype))
                        new=compiler.build(g,backend=backend,schedule=schedule(dtype))
                        values=[]
                        for exe in (old,new):
                            inputs['out'].fill(np.nan);exe(**inputs);values.append(inputs['out'].copy())
                        np.testing.assert_array_equal(values[0].view('u4'),values[1].view('u4'))
                        np.testing.assert_allclose(values[1],expected,rtol=1e-3,atol=1e-3)
                        records.append(dict(dtype=dtype,kind=kind,transposed=transposed,backend=backend))
        print('VIEW_COMPOSITIONS_PASS '+json.dumps(records),flush=True)

def view_projection(a:Buffer,b:Buffer,out:Buffer,rows=Tile('out',1),transposed=False):
    head,first=program_id(1),program_id(0)*rows
    av=a[:,1:-1,1:-2]
    bv=b[:,1:-1,1:-2]
    k=av.shape[2]
    left=load_block(av,(head,first,0),(1,rows,k)).reshape(rows,k)
    if transposed:
        n=bv.shape[1]
        right=load_block(bv,(head,0,0),(1,n,k)).reshape(n,k).T
    else:
        n=bv.shape[2]
        right=load_block(bv,(head,0,0),(1,k,n)).reshape(k,n)
    store_block(out,(head,first,0),(left@right).reshape(1,rows,n))
def view_launch(meta):
    return ((meta['out'].shape[1]+meta['rows']-1)//meta['rows'],meta['out'].shape[0])


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class NativeAutoViewTests(unittest.TestCase):
    def test_normal_grid_entry_uses_physical_proof(self):
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'auto-view'
        compiler=Compiler(cache_dir=root/'cache');rng=np.random.default_rng(26111028)
        a=rng.normal(0,.2,(2,69,68)).astype('f2')
        b=rng.normal(0,.2,(2,35,68)).astype('f2');out=np.empty((2,67,33),'f4')
        for backend in ('c','llvm'):
            proofs=[]
            def physical(*args):
                result=_physical_read(*args)
                if result is not None:proofs.append(result)
                return result
            with ExitStack() as stack:
                executables=[];calls=[]
                for enabled in (False,True):
                    with patch('aks.packed_reference_words._physical_read',physical) if enabled else previous():
                        fn=stack.enter_context(jit(view_projection,compiler=compiler,backend=backend))
                        exe=fn[view_launch].compile(a,b,out,transposed=True)
                        calls.append(stack.enter_context(exe.prepare(a,b,out,transposed=True)))
                        executables.append(exe)
                self.assertTrue(proofs)
                self.assertEqual(executables[0].logical_tiles,executables[1].logical_tiles)
                self.assertEqual(executables[0].workspace_bytes,executables[1].workspace_bytes)
                for _ in range(2):
                    expected=a[:,1:-1,1:-2].astype('f8')@b[:,1:-1,1:-2].astype('f8').swapaxes(-1,-2)
                    values=[]
                    for call in calls:
                        out.fill(np.nan);call();values.append(out.copy())
                    np.testing.assert_array_equal(values[0].view('u4'),values[1].view('u4'))
                    np.testing.assert_allclose(values[1],expected,rtol=5e-5,atol=5e-5)
                    a[:]*=-.5
