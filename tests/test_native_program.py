import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import ProgramBundle, export_program
from aks.graph import _plan_accesses
from aks.native_program import emit_program, export_native_program, program_spec
from aks.program_bundle import _buffer_layout, _layout_plan
import test_program_bundle


class NativeProgramTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_program_bundle.ProgramBundleTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def bundle(self,policy='auto'):
        f = self.fixture
        graph,values = f.program(reverse=True,repeated=True)
        graph = f.pool.prepare_graph(graph.original_calls,policy=policy)
        export_program(graph,f.directory,bindings=values)
        return ProgramBundle(f.directory)

    def test_address_free_deterministic_specs_and_policies(self):
        bundle = self.bundle()
        with patch('ctypes.CDLL',side_effect=AssertionError('loaded code')), \
             patch('subprocess.run',side_effect=AssertionError('compiled')):
            spec = program_spec(bundle)
            source = emit_program(spec)
        self.assertEqual(source,emit_program(json.loads(json.dumps(spec))))
        self.assertNotIn(str(bundle.directory),source)
        self.assertEqual(spec['private_bytes'],sum(s['bytes'] for s in bundle.manifest['storages'] if s['anchor'] is None))
        self.assertEqual([g['pieces'][0]['call'] for g in spec['groups']],[0,1,0])
        self.assertTrue(any(-1 in v['strides'] for v in spec['views']))
        for policy,code in (('static',0),('dynamic',1),('caller',2)):
            self.fixture.rewrite(lambda d:d.update(policy=policy))
            other = program_spec(ProgramBundle(bundle.directory))
            self.assertTrue(all(g['policy']==code for g in other['groups']))
        self.fixture.rewrite(lambda d:d.update(policy='ready'))
        ready = program_spec(ProgramBundle(bundle.directory))
        self.assertTrue(ready['ready'])
        self.assertEqual([g['dependencies'] for g in ready['groups']],[[],[0],[1]])
        self.assertEqual(len(bundle.manifest['dependency_plan']['edges']), 3)

    def test_missing_dependency_rejected_before_compilation(self):
        bundle = self.bundle()
        self.fixture.rewrite(lambda d:d['dependency_plan'].update(edges=[],stages=[[0,1,2]]))
        with patch('ctypes.CDLL',side_effect=AssertionError('load')):
            with self.assertRaisesRegex(ValueError,'memory dependencies'): program_spec(ProgramBundle(bundle.directory))

    def test_dynamic_python_workspace_retains_the_static_c_contract(self):
        f = self.fixture
        demand = dict(version=1, maximum=64, stride_count=1,
                      regions=[(64, ('ne', 'bool', ('stride', 0), ('int', 1)))])
        f.exe.workspace_bytes = 64
        f.exe.metadata['metadata'].update(workspace_bytes=64, workspace_demand=demand)
        f.exe._allocation_demand = demand
        graph, values = f.program()
        export_program(graph, f.directory, bindings=values)
        bundle = ProgramBundle(f.directory)
        saved = bundle.manifest
        spec = program_spec(bundle)
        self.assertEqual(bundle.manifest, saved)
        tensor_slots = {spec['views'][v]['storage'] for c in spec['calls']
                        for v in c['inputs'] + c['outputs']}
        for call in spec['calls']:
            view = spec['views'][call['workspace']]
            self.assertEqual(view['shape'], [64])
            self.assertNotIn(view['storage'], tensor_slots)
            self.assertEqual(spec['storages'][view['storage']]['anchor'], -1)
        self.assertEqual(emit_program(spec), emit_program(json.loads(json.dumps(spec))))

    def test_virtual_overlap_matches_actual_strided_aliases(self):
        base = np.arange(64,dtype='f4')
        for a,b in ((base[::2],base[1::2]),(base[::-2],base[1::2]),(base[3:25],base[14:40]),
                    (base[4:4],base),(base[:4],base[20:24])):
            arrays = [a,b,np.empty(0,'u1'),np.empty(0,'u1')]
            views,_ = _buffer_layout(arrays)
            data = dict(views=views,storages=[],dependencies=[],sequence=[0,1],
                calls=[dict(inputs=[0],outputs=[0],workspace=2),dict(inputs=[1],outputs=[1],workspace=3)])
            actual = _plan_accesses(tuple(SimpleNamespace(inputs=(arr,),outputs=(arr,),workspace=arrays[i+2]) for i,arr in enumerate((a,b))))
            self.assertEqual(_layout_plan(data),actual)

    def test_ready_stage_boundaries_and_wave_merging(self):
        f = self.fixture
        a,b = np.ones(7,'f4'),np.ones(7,'f4')
        calls = (f.exe.prepare(x=a),f.exe.prepare(x=b))
        graph = f.pool.prepare_graph(calls,policy='dynamic')
        export_program(graph,f.directory,bindings=dict(a=a,b=b))
        bundle = ProgramBundle(f.directory)
        from aks.native_deployment import deployment_spec
        operator = deployment_spec(bundle._operators[0])
        operator.update(workers=2,stages=[dict(count=2,policy=0),dict(count=3,policy=1)])
        with patch('aks.native_program.deployment_spec',return_value=operator):
            spec = program_spec(bundle)
            self.assertEqual([[p['count'] for p in g['pieces']] for g in spec['groups']],[[2,2],[3,3]])
            f.rewrite(lambda d:d.update(policy='ready'))
            spec = program_spec(ProgramBundle(f.directory))
            self.assertEqual([g['dependencies'] for g in spec['groups']],[[],[0],[],[2]])
            self.assertEqual([g['pieces'][0]['first'] for g in spec['groups']],[0,2,0,2])

    def test_existing_destination_and_integer_bounds(self):
        bundle = self.bundle()
        with self.assertRaises(FileExistsError): export_native_program(bundle,bundle.directory,compiler=None)
        spec = program_spec(bundle)
        spec['private_bytes']=1<<63
        with self.assertRaisesRegex(ValueError,'int64'): emit_program(spec)

    def test_empty_graph(self):
        f = self.fixture
        export_program(f.pool.prepare_graph(()),f.directory,bindings={})
        spec = program_spec(ProgramBundle(f.directory))
        self.assertEqual((spec['operators'],spec['calls'],spec['groups'],spec['private_bytes']),([],[],[],0))
        self.assertIn('aks_exported_program',emit_program(spec))


if __name__=='__main__': unittest.main()
