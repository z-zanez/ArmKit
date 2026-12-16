"""Whole-program deployment using previously validated numerical libraries."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import numpy.testing

from aks import OperatorBundle, ProgramBundle, export_program
from aks.pool import NativePool
from aks.runtime import Compiler, file_hash


def rebound_buffers(bundle):
    data = bundle.manifest
    backing, values = {}, {}
    for name,index in data['bindings'].items():
        view = data['views'][index]
        slot = view['storage']
        if slot not in backing:
            backing[slot] = np.full(data['storages'][slot]['bytes']+128,0xC3,'u1')
        values[name] = np.ndarray(tuple(view['shape']),dtype=view['dtype'],
            buffer=backing[slot],offset=64+view['offset'],strides=tuple(view['strides']))
    rng = np.random.default_rng(903)
    for name,array in values.items():
        if name != 'result':
            array[:] = rng.integers(-2,3,array.shape) if name.endswith(('_a','_b')) else .5
    return values, backing


def replay_case(directory, *, pool=None):
    bundle = ProgramBundle(directory)
    values, backing = rebound_buffers(bundle)
    with patch.object(Compiler,'__init__',side_effect=AssertionError('compiler discovery')), \
         patch('subprocess.run',side_effect=AssertionError('compiler subprocess')):
        with bundle.prepare(values,pool=pool) as program:
            if pool is None and program._graph.pool.compiler is not None:
                raise AssertionError('deployment unexpectedly has a compiler')
            for _ in range(3):
                values['left_a'] *= -1
                values['right_b'] *= -1
                left = values['left_a'].astype('f8') @ values['left_b'].astype('f8')
                right = values['right_a'].astype('f8') @ values['right_b'].astype('f8')
                if 'left_sa' in values:
                    left *= .25
                    right *= .25
                program()
                np.testing.assert_array_equal(values['result'],left+right)
                np.testing.assert_array_equal(program.outputs[0][0],right if len(program.outputs)==4 else left)
                np.testing.assert_array_equal(program.outputs[1][0],right)
                for storage in backing.values():
                    np.testing.assert_array_equal(storage[:64],0xC3)
                    np.testing.assert_array_equal(storage[-64:],0xC3)
            shape = values['left_a'].shape
            values['left_a'].shape = (*shape,1)
            try:
                program()
            except ValueError:
                pass
            else:
                raise AssertionError('metadata mutation accepted')
            values['left_a'].shape = shape
            plan = program.dependency_plan.to_dict()
    return dict(name=Path(directory).name,replays=3,guards=True,metadata=True,
                compiler_free=True,owned_pool=pool is None,plan=plan)


@unittest.skipUnless(os.environ.get('AKS_PROGRAM_POOL') and os.environ.get('AKS_DEPENDENCY_GRAPH_BUNDLES'),
                     'requires scheduled program deployment fixtures')
class ProgramBundleNativeTests(unittest.TestCase):
    def test_export_and_fresh_process_rebind(self):
        original = Path(os.environ['AKS_DEPENDENCY_GRAPH_BUNDLES'])
        runtime = Path(os.environ['AKS_PROGRAM_POOL'])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS',temporary))/'program-bundle'
            root.mkdir(parents=True)
            runtime_copy = root/'runtime-reference'
            runtime_copy.mkdir()
            shutil.copyfile(runtime, runtime_copy/'pool.so')
            shutil.copyfile(runtime.parent/'artifact.json', runtime_copy/'artifact.json')
            artifact = json.loads((runtime_copy/'artifact.json').read_text())
            self.assertEqual(file_hash(runtime_copy/'pool.so'),artifact['library_sha256'])
            import aks
            native = Path(aks.__file__).parent/'native'
            for key,name in (('source_sha256','omp_execution.cpp'),('header_sha256','pool.h'),('graph_header_sha256','graph.h')):
                self.assertEqual(artifact['metadata'][key],file_hash(native/name))
            cases, references = [], []
            rng = np.random.default_rng(7105)
            with NativePool._from_library(runtime_copy/'pool.so',2) as pool, \
                 patch.object(Compiler,'__init__',side_effect=AssertionError('compiler discovery')):
                for kind in ('f32','i8','scaled','f16','bf16'):
                    for backend in ('c','llvm'):
                        for shared in (0,1):
                            name = f'{kind}-{backend}-{shared}'
                            bundles = [OperatorBundle(original/(name+'-'+role)) for role in ('left','right','join')]
                            left_exe,right_exe = (b.load(pool=pool) for b in bundles[:2])
                            join_exe = bundles[2].load()
                            references.extend(dict(name=name+'-'+role,manifest=b.manifest)
                                              for role,b in zip(('left','right','join'),bundles))
                            values = {}
                            for node in bundles[0].kernel.inputs:
                                storage = np.empty((*node.shape[:-1],node.shape[-1]*2),node.dtype.numpy_name)
                                array = storage[...,::-2]
                                array[:] = rng.integers(-2,3,array.shape) if node.attr('name') in ('a','b') else .5
                                values[node.attr('name')] = array
                            other = {key:array.copy() for key,array in values.items()}
                            other['a'] *= -1
                            for hazards in (False,True):
                                scratch = np.empty(max(left_exe.workspace_bytes,right_exe.workspace_bytes),'u1')
                                dtype = 'i4' if kind=='i8' else 'f4'
                                owners = [np.empty((17,38),dtype) for _ in range(2)]
                                left = left_exe.prepare_launch(**values,outputs=(owners[0][:,::2],),workspace=scratch)
                                right = right_exe.prepare_launch(**other,outputs=(owners[1][:,::2],),
                                    workspace=scratch if hazards else None)
                                join = join_exe.prepare(x=left.outputs[0],y=right.outputs[0])
                                calls = [left,right,join]
                                if hazards:
                                    calls.append(right_exe.prepare_launch(**other,outputs=left.outputs,workspace=scratch))
                                bindings = {**{'left_'+k:a for k,a in values.items()},
                                            **{'right_'+k:a for k,a in other.items()},'result':join.outputs[0]}
                                for policy in ('auto','ready'):
                                    graph = pool.prepare_graph(calls,policy=policy)
                                    case_name = name+'-'+policy+('-hazards' if hazards else '-branches')
                                    path = export_program(graph,root/case_name,bindings=bindings)
                                    result = replay_case(path,pool=pool)
                                    self.assertEqual(result['plan'],graph.dependency_plan.to_dict())
                                    cases.append(result)
                            print('PROGRAM_BUNDLE_CASE_PASS',name,flush=True)
            # The consumer sees only exported programs and no compilation cache.
            moved = root.with_name('program-bundle-relocated')
            root.rename(moved)
            consumer = moved/'consumer.json'
            environment = dict(os.environ,AKS_CACHE_DIR=str(moved/'unused-cache'),
                               AKS_CC='/compiler-unavailable',PATH='/compiler-unavailable')
            completed = subprocess.run([sys.executable,str(Path(__file__).resolve()),'--consume',str(moved),str(consumer)],
                env=environment,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=240)
            (moved/'consumer.stdout').write_text(completed.stdout)
            (moved/'consumer.stderr').write_text(completed.stderr)
            self.assertEqual(completed.returncode,0,completed.stdout+completed.stderr)
            self.assertFalse((moved/'unused-cache').exists())
            fresh = json.loads(consumer.read_text())
            self.assertEqual(len(fresh),80)
            self.assertEqual({r['name'] for r in fresh},{r['name'] for r in cases})
            (moved/'results.json').write_text(json.dumps(dict(cases=cases,references=references,
                fresh_process=fresh,numerical_compilation=False,performance_comparison=False,release_accepted=False),indent=2)+'\n')


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--consume':
        directory = Path(sys.argv[2])
        records = [replay_case(path.parent) for path in sorted(directory.glob('*/program.json'))]
        Path(sys.argv[3]).write_text(json.dumps(records,indent=2)+'\n')
        print('PROGRAM_CONSUMER_PASS',len(records))
    else:
        unittest.main()
