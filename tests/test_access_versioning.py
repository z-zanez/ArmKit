from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, input_tensor
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.lowering import Instruction, Lowerer, Value
from aks.access_versioning import version_affine_reads
from access_versioning_candidate import enabled, previous
from single_pass_reads_candidate import enabled as direct_reads
from test_read_demand import fixture
from test_sve_axis_reduction import TARGET, SCHEDULE


def flatten(body):
    return [i for ins in body for i in (ins, *flatten(ins.body))]


class AccessVersioningTests(unittest.TestCase):
    def setUp(self):
        self.lowerer = object.__new__(Lowerer)
        self.lowerer.counter = 100
        self.iv = Value('iv', 'i64')
        self.stride = Value('stride', 'i64')
        self.pg = Value('pg', 'vpred')
        self.index = Value('index', 'vi32')
        self.zero = Value('zero', 'vf32')
        self.loaded = Value('loaded', 'vf32')
        self.gather = Instruction('arm_gather', self.loaded,
            (self.pg, self.index, self.zero, self.stride, self.iv),
            dict(input=0, storage='f32', affine_view=True, index_extent=16))
        self.loop = Instruction('for', attrs=dict(iv=self.iv, extent=7), body=[
            Instruction('stride', self.stride, attrs={'slot':0}), self.gather,
            Instruction('arm_store', args=(self.pg,self.iv,self.loaded),attrs={'output':0})])

    def test_guards_outside_loop_and_fresh_ssa(self):
        output = version_affine_reads(self.lowerer,[self.loop])
        branches = [i for i in output if i.op == 'if']
        self.assertEqual(len(branches),2)
        left, right = [b.body[0] for b in branches]
        self.assertNotEqual(left.attrs['iv'],right.attrs['iv'])
        for branch, direct in ((left,True),(right,False)):
            load = next(i for i in branch.body if i.op == 'arm_gather')
            self.assertEqual(bool(load.attrs.get('unit_stride')),direct)
            self.assertEqual(bool(load.attrs.get('non_unit_stride')),not direct)
            self.assertEqual(branch.body[-1].args[2],load.result)
        self.assertNotIn('unit_stride',self.gather.attrs)
        self.assertFalse(any(i.op == 'arm_gather' for i in output))

    def test_mixed_descriptors_do_not_claim_each_stride_is_nonunit(self):
        other = Value('other_stride','i64')
        load = replace(self.gather,result=Value('other_load','vf32'),
                       args=(*self.gather.args[:3],other,self.iv))
        loop = replace(self.loop,body=[*self.loop.body,
            Instruction('stride',other,attrs={'slot':1}),load])
        output = version_affine_reads(self.lowerer,[loop])
        self.assertTrue(any(i.attrs.get('unit_stride') for i in flatten(output)))
        self.assertFalse(any(i.attrs.get('non_unit_stride') for i in flatten(output)))

    def test_no_speculation_or_unbounded_cloning(self):
        for op in ('load','add','mul'):
            bad = replace(self.loop,body=[Instruction(op,self.stride),self.gather])
            self.assertEqual(version_affine_reads(self.lowerer,[bad]),[bad])
        for loop in (replace(self.loop,op='while'),replace(self.loop,op='arm_stream')):
            self.assertEqual(version_affine_reads(self.lowerer,[loop]),[loop])
        for option in (dict(instruction_limit=1),dict(descriptor_limit=0)):
            self.assertEqual(version_affine_reads(self.lowerer,[self.loop],**option),[self.loop])
        empty = replace(self.loop,attrs={**self.loop.attrs,'extent':0})
        output = version_affine_reads(self.lowerer,[empty])
        self.assertTrue(all(i.attrs['extent'] == 0 for i in flatten(output) if i.op=='for'))

    def test_emitters_and_typed_complete_read_consumers(self):
        from llvmlite import binding
        graphs = [fixture(kind,(7,257)) for kind in ('pointwise','bias','sliced','reduction','vertical','half','integer','dependent','shared')]
        for dtype in ('f16','bf16','i8','u8','i32','bool'):
            x = input_tensor('x',(7,257),dtype)
            graphs.append(Kernel('typed',x.cast('f32')+.25))
        for graph in graphs:
            with direct_reads():
                with previous():
                    prior = lower_sve(graph,SCHEDULE,TARGET)
                with enabled():
                    current = lower_sve(graph,SCHEDULE,TARGET)
            self.assertEqual(current.workspace_bytes,prior.workspace_bytes)
            VectorCEmitter().emit(current)
            binding.parse_assembly(VectorLLVMEmitter().emit(current)).verify()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1','scheduled Arm execution required')
class NativeAccessVersioningTests(unittest.TestCase):
    def test_default_matches_measured_existing_policy(self):
        import json
        from aks.runtime import Compiler
        compiler = Compiler()
        backend = os.environ['AKS_READ_BACKEND']
        expected = json.loads(Path(os.environ['AKS_ACCESS_EXPECTATIONS']).read_text())
        checked = []
        for row in expected:
            if row['backend'] != backend: continue
            if row['kind'].startswith('typed_'):
                x = input_tensor('x',row['shape'],row['kind'][6:])
                graph = Kernel('typed_read',x.cast('f32')+.25)
            else:
                graph = fixture(row['kind'],row['shape'])
            exe = compiler.build(graph,backend=backend,schedule=SCHEDULE)
            self.assertEqual(exe.metadata['library_sha256'],row['library_sha256'][1])
            self.assertEqual(exe.workspace_bytes,row['workspace_bytes'][1])
            checked.append(row)
        self.assertEqual(len(checked),24)
        output = Path(os.environ['AKS_TEST_ARTIFACTS'])/'access-versioning-default-identities.json'
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(dict(status='passed',records=checked),indent=2)+'\n')

    def test_mixed_descriptors_rebind_and_strided_output(self):
        from aks.runtime import Compiler
        from test_sve_axis_reduction import exact_equal
        compiler = Compiler()
        x,y = (input_tensor(n,(7,33)) for n in ('x','y'))
        graph = Kernel('mixed_versioned',(x+.125)*(y-.25))
        schedule = replace(SCHEDULE,output_layout='strided')
        with direct_reads(),enabled():
            exe = compiler.build(graph,backend=os.environ['AKS_READ_BACKEND'],schedule=schedule)
        base = np.arange(231,dtype='f4').reshape(7,33)/256
        variants = (base,np.asfortranarray(base),base[::-1,::-1],np.broadcast_to(base[:1],base.shape))
        for a in variants:
            for b in variants:
                storage = np.full((9,35),93,'f4')
                output = storage[1:-1,1:-1][:,::-1]
                call = exe.native(compiler).prepare(x=a,y=b,outputs=(output,))
                call()
                exact_equal(output,graph.interpret(x=a,y=b)[0])
                np.testing.assert_array_equal(storage[[0,-1]],93)
                np.testing.assert_array_equal(storage[:,[0,-1]],93)

    def test_guards_mutation_special_values_and_exports(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from test_sve_axis_reduction import exact_equal
        compiler = Compiler()
        backend = os.environ['AKS_READ_BACKEND']
        for dtype in ('f32','f16','bf16','i32','i8','u8','bool'):
            x = input_tensor('x',(7,33),dtype)
            graph = Kernel('versioned_read', x.cast('f32')+.25)
            with direct_reads(), enabled():
                exe = compiler.build(graph,backend=backend,schedule=SCHEDULE)
            base = np.arange(231).reshape(x.shape).astype(x.dtype.numpy_name)
            if x.dtype.floating:
                base[0,:5] = [0.,-0.,np.inf,-np.inf,np.nan]
            for array in (base,np.asfortranarray(base),base[::-1,::-1]):
                backing = np.full(231+32,93,'f4')
                output = backing[16:-16].reshape(x.shape)
                scratch = np.full(exe.workspace_bytes+128,165,'u1')
                call = exe.native(compiler).prepare(x=array,outputs=(output,),workspace=scratch[64:-64])
                for _ in range(2):
                    call()
                    exact_equal(output,graph.interpret(x=array)[0])
                    np.testing.assert_array_equal(backing[:16],93)
                    np.testing.assert_array_equal(backing[-16:],93)
                    np.testing.assert_array_equal(scratch[:64],165)
                    np.testing.assert_array_equal(scratch[-64:],165)
                    array[...] = np.flip(array,axis=0).copy()
            if dtype in ('f32','f16'):
                path = Path(os.environ['AKS_TEST_ARTIFACTS'])/f'versioned-{backend}-{dtype}'
                export_bundle(exe,path)
                with patch.object(type(compiler),'_build_artifact',side_effect=AssertionError('unexpected compilation')):
                    loaded = OperatorBundle(path).load()
                    exact_equal(loaded(x=base)[0],graph.interpret(x=base)[0])


if __name__ == '__main__': unittest.main()
