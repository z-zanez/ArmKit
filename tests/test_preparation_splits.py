from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, OperatorBundle, Schedule, export_bundle, input_tensor
from aks.lowering import Instruction, Value
from aks.preparation_lowering import emit_preparation_stage, _split_vector_preparation
from aks.shared_launch import lower_shared
from tests import test_fp32_grid as grids


def schedule(**options):
    return Schedule(matrix_engine='sme',tile=(32,32,7),threads=4,task_shape=(48,48),
                    shared_packing=True,pack_rhs=True,za_pack=True,output_layout='strided',**options)


class PreparationSplitTests(unittest.TestCase):
    def test_contract_and_defaults(self):
        self.assertNotIn('preparation_splits',schedule().to_dict())
        value = schedule(preparation_splits=3)
        self.assertEqual(value.child_schedule().preparation_splits,1)
        self.assertEqual(Schedule(**value.to_dict()),value)
        for invalid in (0,-1,True,1.5):
            with self.assertRaises(ValueError): schedule(preparation_splits=invalid)
        with self.assertRaises(ValueError): Schedule(preparation_splits=2)
        with self.assertRaises(ValueError): schedule(preparation_splits=5)

    def test_real_emitters_unchanged_workspace_and_consumers(self):
        for bits in (128,512):
            for streaming in (False,True):
                old_schedule = replace(schedule(streaming_packing=streaming),tile=(bits//16,bits//16,7))
                kernel = grids.make_kernel((65,67,19),True)
                old = lower_shared(kernel,old_schedule,grids.target(bits))
                new = lower_shared(kernel,replace(old_schedule,preparation_splits=3),grids.target(bits))
                self.assertEqual(len(new.producers),3*len(old.producers))
                self.assertEqual(new.plan.to_dict()['workspace_bytes'],old.plan.to_dict()['workspace_bytes'])
                for backend in ('llvm','c'):
                    for a,b in zip(old.consumers,new.consumers):
                        self.assertEqual(emit_preparation_stage(a,backend),emit_preparation_stage(b,backend))
                    for stage in new.producers: emit_preparation_stage(stage,backend)

    def test_static_iteration_partition_is_disjoint_and_complete(self):
        stages = lower_shared(grids.make_kernel((65,67,19)),schedule(),grids.target())
        original = stages.producers[0].program
        region = type('Region',(),{'layout':(('kind','vector-view'),('storage','f32'))})()
        for extent in range(34):
            for pieces in (2,3,4):
                visits = []
                program = replace(original,body=[Instruction('for',attrs={'iv':Value('test_index','i64'),'extent':extent})])
                for shard in range(pieces):
                    loop = _split_vector_preparation(program,region,shard,pieces).body[0]
                    start = loop.body[0].attrs['value']
                    visits.extend(range(start,start+loop.attrs['extent']))
                self.assertEqual(visits,list(range(extent)))

    def test_other_preparation_types_are_not_silently_split(self):
        a,b = input_tensor('a',(33,19),'f16'),input_tensor('b',(19,35),'f16')
        target = replace(grids.target(),features=grids.target().features+('sme-f16f32',))
        with self.assertRaisesRegex(NotImplementedError,'FP32 vector-view'):
            lower_shared(Kernel('half_split',a@b),replace(schedule(preparation_splits=2),pack_rhs=False,tile=(32,32,8)),target)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','scheduled SME required')
class NativePreparationSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        from aks.pool import NativePool
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS',cls.temporary.name))/'preparation-splits'
        cls.root.mkdir(parents=True,exist_ok=True)
        cls.compiler = Compiler(cache_dir=cls.root/'kernels')
        cls.pool = NativePool(4,compiler=cls.compiler)
        cls.base = replace(schedule(),tile=(cls.pool.target.sme_bits//16,cls.pool.target.sme_bits//16,7))

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()
        cls.temporary.cleanup()

    def test_bitwise_workspace_layouts_and_guards(self):
        rng = np.random.default_rng(1941)
        a = rng.integers(0,2**32,(65,19),dtype='u4').view('f4')
        b = rng.integers(0,2**32,(19,67),dtype='u4').view('f4')
        kernel = grids.make_kernel((65,67,19))
        for backend in ('llvm','c'):
            for streaming in (False,True):
                base = replace(self.base,streaming_packing=streaming)
                executables = [self.compiler.build(kernel,backend=backend,pool=self.pool,
                               schedule=replace(base,preparation_splits=s)) for s in (1,3)]
                self.assertEqual(executables[0].workspace_bytes,executables[1].workspace_bytes)
                for inputs in (dict(a=a.copy(),b=b.copy()),dict(a=a.copy(order='F'),b=b.copy(order='F')),
                               dict(a=a[:,::-1],b=b[::-1,:]),dict(a=a[::-1,:],b=b[:,::-1])):
                    workspaces, results = [], []
                    for executable in executables:
                        scratch = np.full(executable.workspace_bytes+128,165,'u1')
                        backing = np.full((65,134),73,'f4')
                        output = backing[:,::-2]
                        call = executable.prepare_launch(**inputs,outputs=(output,),workspace=scratch[64:-64])
                        for _ in range(2): call()
                        np.testing.assert_array_equal(backing[:,::2],73)
                        np.testing.assert_array_equal(scratch[:64],165)
                        np.testing.assert_array_equal(scratch[-64:],165)
                        workspaces.append(scratch)
                        results.append(output.view('u4').copy())
                    np.testing.assert_array_equal(workspaces[0],workspaces[1])
                    np.testing.assert_array_equal(results[0],results[1])

    def test_zero_and_singleton_shapes(self):
        for shape in ((1,19,7),(33,17,0),(0,17,13)):
            kernel = grids.make_kernel(shape)
            inputs = dict(a=np.ones((shape[0],shape[2]),'f4'),b=np.ones((shape[2],shape[1]),'f4'))
            for backend in ('llvm','c'):
                executable = self.compiler.build(kernel,backend=backend,pool=self.pool,
                    schedule=replace(self.base,preparation_splits=2,streaming_packing=True))
                np.testing.assert_array_equal(executable(**inputs)[0],np.full(shape[:2],shape[2],'f4'))

    def test_bundle_reconstruction_and_compiler_free_reuse(self):
        kernel = grids.make_kernel((49,51,17))
        for backend in ('llvm','c'):
            executable = self.compiler.build(kernel,backend=backend,pool=self.pool,
                schedule=replace(self.base,preparation_splits=2,streaming_packing=True))
            directory = export_bundle(executable,self.root/('bundle-'+backend))
            with patch('subprocess.run',side_effect=AssertionError('AOT compilation forbidden')):
                bundle = OperatorBundle(directory)
                with bundle.create_pool(cpus=self.pool.cpus) as pool:
                    loaded = bundle.load(pool=pool)
                    for value in (1.,-2.):
                        inputs = dict(a=np.full((49,17),value,'f4'),b=np.ones((17,51),'f4'))
                        np.testing.assert_array_equal(loaded(**inputs)[0],np.full((49,51),17*value,'f4'))


if __name__=='__main__': unittest.main()
