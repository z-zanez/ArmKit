"""Inferred dependency plans over existing validated AOT branch kernels."""
import ctypes
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import numpy.testing

from aks import OperatorBundle
from aks.pool import NativePool, PoolError
from aks.runtime import Compiler, file_hash


@unittest.skipUnless(os.environ.get('AKS_DEPENDENCY_GRAPH_BUNDLES'),'requires scheduled AOT branch fixtures')
class NativeDependencyGraphTests(unittest.TestCase):
    def test_inferred_execution(self):
        original=Path(os.environ['AKS_DEPENDENCY_GRAPH_BUNDLES'])
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(os.environ.get('AKS_TEST_ARTIFACTS',temporary))/'dependency-graph'
            root.mkdir(parents=True)
            compiler=Compiler()
            records=[]
            artifacts=[]
            rng=np.random.default_rng(48013)
            with NativePool(2,compiler=compiler) as pool, patch.object(Compiler,'build',side_effect=AssertionError('numerical compilation')):
                for kind in ('f32','i8','scaled','f16','bf16'):
                    for backend in ('c','llvm'):
                        for shared in (0,1):
                            name=f'{kind}-{backend}-{shared}'
                            bundles=[]
                            for role in ('left','right','join'):
                                src=OperatorBundle(original/(name+'-'+role))
                                target=root/(name+'-'+role)
                                target.mkdir()
                                for relative in ('manifest.json',*src.manifest['files']):
                                    destination=target/relative
                                    destination.parent.mkdir(parents=True,exist_ok=True)
                                    shutil.copyfile(src.directory/relative,destination)
                                    self.assertEqual(file_hash(destination),file_hash(src.directory/relative))
                                copied=OperatorBundle(target)
                                self.assertEqual(copied.manifest,src.manifest)
                                artifacts.append(dict(name=name+'-'+role,manifest_sha256=file_hash(target/'manifest.json')))
                                bundles.append(copied)
                            with patch('subprocess.run',side_effect=AssertionError('AOT load compiled')):
                                left_exe,right_exe=(bundle.load(pool=pool) for bundle in bundles[:2])
                                join_exe=bundles[2].load()
                            values={}
                            for node in bundles[0].kernel.inputs:
                                owner=np.empty((*node.shape[:-1],node.shape[-1]*2),node.dtype.numpy_name)
                                array=owner[...,::2]
                                array[:]=rng.integers(-2,3,array.shape) if node.attr('name') in ('a','b') else 0.5
                                values[node.attr('name')]=array
                            right_values={key:array.copy() for key,array in values.items()}
                            right_values['a']*=-1
                            dtype='i4' if kind=='i8' else 'f4'
                            owners=[np.full((17,38),-91,dtype) for _ in range(2)]
                            scratch=[np.full(exe.workspace_bytes+128,0xC3,'u1') for exe in (left_exe,right_exe)]
                            left=left_exe.prepare_launch(**values,outputs=(owners[0][:,::2],),workspace=scratch[0][64:-64])
                            right=right_exe.prepare_launch(**right_values,outputs=(owners[1][:,::2],),workspace=scratch[1][64:-64])
                            join=join_exe.prepare(x=left.outputs[0],y=right.outputs[0])
                            extra=join_exe.prepare(x=np.ones((17,19),dtype),y=np.ones((17,19),dtype))
                            calls=(left,right,join,extra)
                            for policy in ('auto','static','dynamic','caller'):
                                for mode in ('ctypes','native'):
                                    plan=pool.prepare_graph(calls,policy=policy,dispatch=mode,
                                        buffer_checks='native' if mode=='native' else 'python')
                                    self.assertEqual(plan.dependency_plan.stages,((0,1,3),(2,)))
                                    self.assertIs(plan.outputs[2][0],join.outputs[0])
                                    for repeat in range(3):
                                        values['a']*=-1; right_values['a']*=-1
                                        plan()
                                        reference=values['a'].astype('f8')@values['b'].astype('f8')
                                        if kind=='scaled': reference*=0.25
                                        np.testing.assert_array_equal(left.outputs[0],reference)
                                        np.testing.assert_array_equal(right.outputs[0],-reference)
                                        np.testing.assert_array_equal(join.outputs[0],0)
                                        np.testing.assert_array_equal(extra.outputs[0],2)
                                        for owner in owners: np.testing.assert_array_equal(owner[:,1::2],-91)
                                        for storage in scratch:
                                            np.testing.assert_array_equal(storage[:64],0xC3)
                                            np.testing.assert_array_equal(storage[-64:],0xC3)
                                    with left._guard._claim(),self.assertRaises(RuntimeError): plan()
                                    shape=values['a'].shape
                                    values['a'].shape=(*shape,1)
                                    with self.assertRaises(ValueError): plan()
                                    values['a'].shape=shape
                                    prototype=ctypes.CFUNCTYPE(ctypes.c_int,ctypes.POINTER(ctypes.c_void_p),
                                        ctypes.POINTER(ctypes.c_void_p),ctypes.POINTER(ctypes.c_int64),ctypes.c_void_p)
                                    fail=prototype(lambda *_:71)
                                    original_function=plan._tasks[0].function
                                    plan._tasks[0].function=ctypes.cast(fail,ctypes.c_void_p).value
                                    join.outputs[0].fill(-99)
                                    try:
                                        with self.assertRaises(PoolError): plan()
                                        np.testing.assert_array_equal(join.outputs[0],-99)
                                    finally: plan._tasks[0].function=original_function
                                    plan()
                                    np.testing.assert_array_equal(join.outputs[0],0)
                                    records.append(dict(name=name,policy=policy,mode=mode,plan=plan.dependency_plan.to_dict(),
                                        replays=3,guards=True,failure_barrier=True,recovery=True))
                            capacity=max(left_exe.workspace_bytes,right_exe.workspace_bytes)
                            common=np.empty(capacity,'u1')
                            first=left_exe.prepare_launch(**values,workspace=common)
                            second=right_exe.prepare_launch(**right_values,workspace=common)
                            tail=join_exe.prepare(x=first.outputs[0],y=second.outputs[0])
                            reused=pool.prepare_graph((first,second,tail))
                            self.assertEqual(reused.dependency_plan.stages,((0,),(1,),(2,)))
                            reused()
                            np.testing.assert_array_equal(tail.outputs[0],0)
                            overwrite=right_exe.prepare_launch(**right_values,outputs=left.outputs)
                            ordered=pool.prepare_graph((*calls,overwrite))
                            self.assertEqual(ordered.dependency_plan.stages,((0,1,3),(2,),(4,)))
                            ordered()
                            np.testing.assert_array_equal(join.outputs[0],0)
                            np.testing.assert_array_equal(left.outputs[0],-reference)
                            print('DEPENDENCY_GRAPH_CASE_PASS',name,flush=True)
            with self.assertRaises(RuntimeError): plan()
            (root/'results.json').write_text(json.dumps(dict(cases=records,artifacts=artifacts,
                workspace_reuse_cases=20,overwrite_cases=20,aot_only=True,
                performance_comparison=False,release_accepted=False),indent=2)+'\n')


if __name__=='__main__': unittest.main()
