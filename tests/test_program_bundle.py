import ctypes
import gc
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from aks import ProgramBundle, export_program
from aks.program_bundle import _buffer_layout, _defined_reads, _dense
import test_bundle as bundles
import test_stages as stages


class ProgramBundleTests(unittest.TestCase):
    def setUp(self):
        self.fixture = bundles.BundleTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        stage = stages.StageTests()
        stage.setUp()
        self.addCleanup(stage.doCleanups)
        self.pool = stage.pool
        self.pool.cpus = (0,1)
        self.exe = self.fixture.fixture()
        self.exe._check_target = lambda *_: None
        callback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p)
        def execute(inputs, outputs, strides, workspace):
            for i in range(7):
                value = ctypes.c_float.from_address(inputs[0]+i*strides[0]*4).value
                ctypes.c_float.from_address(outputs[0]+i*4).value = value*2
            return 0
        self.exe._call = callback(execute)
        self.pool.library = self.exe.library
        self.directory = self.fixture.root/'program'

    def program(self, *, reverse=False, repeated=False):
        x = np.arange(7,dtype='f4')
        if reverse: x = x[::-1]
        first = self.exe.prepare(x=x)
        last = self.exe.prepare(x=first.outputs[0])
        calls = (first,last,first) if repeated else (first,last)
        graph = self.pool.prepare_graph(calls)
        return graph, dict(x=x,z=last.outputs[0])

    def prepare(self, bundle, bindings, **kwargs):
        with patch('aks.bundle.OperatorBundle.load', return_value=self.exe), \
             patch('subprocess.run', side_effect=AssertionError('program load compiled')):
            return bundle.prepare(bindings, pool=self.pool, **kwargs)

    def rewrite(self, action):
        path = self.directory/'program.json'
        data = json.loads(path.read_text())
        action(data)
        path.write_text(json.dumps(data))

    def test_export_relocation_private_intermediate_and_replay(self):
        graph, values = self.program(reverse=True)
        with patch('ctypes.CDLL', side_effect=AssertionError('export loaded code')):
            export_program(graph,self.directory,bindings=values)
            bundle = ProgramBundle(self.directory)
        self.assertEqual(bundle.manifest['policy'],'auto')
        moved = self.directory.with_name('relocated')
        self.directory.rename(moved)
        bundle = ProgramBundle(moved)
        fresh = dict(x=np.arange(7,dtype='f4')[::-1],z=np.empty(7,'f4'))
        with self.prepare(bundle,fresh) as program:
            for _ in range(3):
                fresh['x'] += 1
                program()
                np.testing.assert_array_equal(fresh['z'],fresh['x']*4)
            self.assertEqual(program.dependency_plan,graph.dependency_plan)
            self.assertFalse(np.shares_memory(program.outputs[0][0],graph.outputs[0][0]))
            fresh['x'].shape = (1,7)
            with self.assertRaisesRegex(ValueError,'metadata'): program()
            fresh['x'].shape = (7,)
            with patch('aks.program_bundle.os.getpid',return_value=-1):
                with self.assertRaisesRegex(RuntimeError,'fork'): program()
                with self.assertRaisesRegex(RuntimeError,'fork'): program.close()
        with self.assertRaisesRegex(RuntimeError,'closed'): program()
        with self.pool._borrow(): pass

    def test_stride_guarded_workspace_uses_bound_demand_and_rejects_underallocation(self):
        demand = dict(version=1, maximum=64, stride_count=1,
                      regions=[(64, ('ne', 'bool', ('stride', 0), ('int', 1)))])
        self.exe.workspace_bytes = 64
        self.exe.metadata['metadata'].update(workspace_bytes=64, workspace_demand=demand)
        self.exe._allocation_demand = demand
        graph, values = self.program()
        self.assertTrue(all(call.workspace.nbytes == 0 for call in graph.original_calls))
        export_program(graph, self.directory, bindings=values)
        bundle = ProgramBundle(self.directory)
        with self.prepare(bundle, values) as loaded:
            loaded()
            np.testing.assert_array_equal(values['z'], values['x']*4)

        def reverse_input(data):
            view = data['views'][data['calls'][0]['inputs'][0]]
            view.update(offset=24, strides=[-4])

        self.rewrite(reverse_input)
        with self.assertRaisesRegex(ValueError, 'program workspace too small'):
            ProgramBundle(self.directory)

    def test_alias_bindings_and_unexpected_alias_rejection(self):
        graph, values = self.program()
        values['input_alias'] = values['x'].view()
        export_program(graph,self.directory,bindings=values)
        bundle = ProgramBundle(self.directory)
        x = np.arange(7,dtype='f4')
        fresh = dict(x=x,input_alias=x.view(),z=np.empty(7,'f4'))
        with self.prepare(bundle,fresh) as program:
            program()
            np.testing.assert_array_equal(fresh['z'],x*4)
        fresh['input_alias'] = x.copy()
        with self.assertRaisesRegex(ValueError,'alias'): self.prepare(bundle,fresh)
        fresh['input_alias'] = x.view()
        fresh['z'] = x
        with self.assertRaisesRegex(ValueError,'overlap'): self.prepare(bundle,fresh)

    def test_live_in_budget_lifetime_and_repeated_call(self):
        graph, values = self.program(repeated=True)
        with self.assertRaisesRegex(ValueError,'read-before-write'):
            export_program(graph,self.directory,bindings={'z':values['z']})
        self.assertFalse(self.directory.exists())
        export_program(graph,self.directory,bindings=values)
        bundle = ProgramBundle(self.directory)
        with self.assertRaisesRegex(ValueError,'budget'): self.prepare(bundle,values,max_internal_bytes=0)
        program = self.prepare(bundle,values)
        self.assertIs(program._graph.calls[0],program._graph.calls[2])
        program()
        np.testing.assert_array_equal(values['z'],values['x']*4)
        ref = weakref.ref(values['x'])
        del graph, values
        gc.collect()
        self.assertIsNotNone(ref())
        program.close()

    def test_reject_missing_names_contract_changes_and_overwrite(self):
        graph, values = self.program()
        export_program(graph,self.directory,bindings=values)
        with self.assertRaises(FileExistsError): export_program(graph,self.directory,bindings=values)
        bundle = ProgramBundle(self.directory)
        with self.assertRaisesRegex(ValueError,'names'): self.prepare(bundle,{'x':values['x']})
        with self.assertRaisesRegex(ValueError,'contract'): self.prepare(bundle,dict(values,x=np.zeros(7,'f8')))
        with self.assertRaisesRegex(ValueError,'contract'): self.prepare(bundle,dict(values,x=values['x'][::-1]))
        with self.assertRaises(ValueError): self.prepare(bundle,values,max_internal_bytes=True)

    def test_manifest_corruption_and_dependency_validation(self):
        graph, values = self.program()
        export_program(graph,self.directory,bindings=values)
        original = (self.directory/'program.json').read_bytes()
        changes = [lambda d:d['views'][0].update(offset=1<<30),
                   lambda d:d['dependency_plan']['edges'].clear(),
                   lambda d:d['calls'][0].update(operator=99),
                   lambda d:d['bindings'].update(x=99),
                   lambda d:d['files'].update({'../escape':'0'*64}),
                   lambda d:d['storages'][0].update(bytes=-1)]
        for action in changes:
            (self.directory/'program.json').write_bytes(original)
            self.rewrite(action)
            with self.assertRaises((ValueError,KeyError)): ProgramBundle(self.directory)
        (self.directory/'program.json').write_bytes(original)
        runtime = self.directory/'runtime/pool.so'
        runtime.write_bytes(runtime.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'hash'): ProgramBundle(self.directory)

    def test_layout_groups_do_not_split_at_empty_views(self):
        base = np.empty(30,'u1')
        arrays = [base[:20],base[10:10],base[15:]]
        views, groups = _buffer_layout(arrays)
        self.assertEqual(views[0]['storage'],views[2]['storage'])
        self.assertEqual(groups[views[0]['storage']][1]-groups[views[0]['storage']][0],30)
        self.assertFalse(_dense(dict(dtype='float32',shape=[2,2],strides=[0,12])))
        self.assertTrue(_dense(dict(dtype='float32',shape=[2,2],strides=[-4,8])))

    def test_malformed_schema_rejected_before_loading(self):
        graph, values = self.program()
        export_program(graph,self.directory,bindings=values)
        original = (self.directory/'program.json').read_bytes()
        changes = [lambda d:d.pop('views'), lambda d:d.update(calls=None),
            lambda d:d.update(operators=[{}]), lambda d:d.update(files=[]),
            lambda d:d['views'][0].update(dtype={}),
            lambda d:d['storages'][0].update(anchor=[]),
            lambda d:d['calls'][0].update(inputs=0),
            lambda d:d['dependency_plan']['edges'][0].update(reasons=None),
            lambda d:d['dependency_plan'].update(stages=[[False],[True]]),
            lambda d:d.update(dependencies=[[False,1]]),
            lambda d:d.update(dependencies=[[0]])]
        with patch('ctypes.CDLL',side_effect=AssertionError('invalid manifest loaded code')):
            for change in changes:
                with self.subTest(change=change):
                    (self.directory/'program.json').write_bytes(original)
                    self.rewrite(change)
                    with self.assertRaises(ValueError): ProgramBundle(self.directory)

    def test_missing_hazard_rejected_on_rebind(self):
        graph, values = self.program()
        export_program(graph,self.directory,bindings=values)
        self.rewrite(lambda d:d['dependency_plan'].update(edges=[],stages=[[0,1]]))
        bundle = ProgramBundle(self.directory)
        with self.assertRaisesRegex(ValueError,'dependency plan differs'):
            self.prepare(bundle,values)

    def test_owned_pool_cleanup_and_close_retry(self):
        graph, values = self.program()
        export_program(graph,self.directory,bindings=values)
        bundle = ProgramBundle(self.directory)
        with patch('aks.program_bundle.NativePool._from_library',return_value=self.pool), \
             patch.object(self.pool,'close') as close:
            with patch('aks.bundle.OperatorBundle.load',side_effect=ValueError('load failed')):
                with self.assertRaisesRegex(ValueError,'load failed'): bundle.prepare(values)
            close.assert_called_once_with()
            close.reset_mock()
            with patch('aks.bundle.OperatorBundle.load',return_value=self.exe):
                program = bundle.prepare(values)
            close.side_effect = RuntimeError('close failed')
            with self.assertRaisesRegex(RuntimeError,'close failed'): program.close()
            self.assertFalse(program._closed)
            close.side_effect = None
            program.close()
            program.close()
            self.assertEqual(close.call_count,2)

    def test_readonly_input_and_public_dictionary_snapshot(self):
        graph, values = self.program()
        values['x'].flags.writeable = False
        # Reprepare after freezing metadata rather than changing a bound graph.
        first = self.exe.prepare(x=values['x'])
        last = self.exe.prepare(x=first.outputs[0],outputs=(values['z'],))
        graph = self.pool.prepare_graph((first,last))
        export_program(graph,self.directory,bindings=values)
        with self.prepare(ProgramBundle(self.directory),values) as program:
            values.clear()
            program()
            np.testing.assert_array_equal(program.bindings['z'],np.arange(7)*4)
            self.assertFalse(program._graph.original_calls[0].inputs[0].flags.writeable)

    def test_private_live_in_coverage_is_not_bounding_box_coverage(self):
        def view(offset, shape, strides):
            return dict(storage=0,offset=offset,shape=shape,strides=strides,dtype='float32',writeable=True)
        data = dict(views=[view(0,[2,2],[0,12]),view(0,[4],[4])], bindings={},
            sequence=[0,1],calls=[dict(inputs=[],outputs=[0]),dict(inputs=[1],outputs=[])])
        with self.assertRaisesRegex(ValueError,'read-before-write'): _defined_reads(data)
        data['views'] = [view(0,[2],[4]),view(8,[2],[4]),view(0,[4],[4])]
        data['calls'] = [dict(inputs=[],outputs=[0,1]),dict(inputs=[2],outputs=[])]
        _defined_reads(data)
        data['views'][1]['offset'] = 12
        with self.assertRaisesRegex(ValueError,'read-before-write'): _defined_reads(data)

    def test_readonly_anchor_cannot_grant_write_access(self):
        x = np.arange(7,dtype='f4')
        readonly = x.view()
        readonly.flags.writeable = False
        call = self.exe.prepare(x=x,outputs=(x,))
        graph = self.pool.prepare_graph((call,))
        with self.assertRaisesRegex(ValueError,'writable public anchor'):
            export_program(graph,self.directory,bindings={'readonly':readonly})
        self.assertFalse(self.directory.exists())
        export_program(graph,self.directory,bindings={'readonly':readonly,'writable':x})
        bundle = ProgramBundle(self.directory)
        slot = bundle.manifest['views'][bundle.manifest['bindings']['readonly']]['storage']
        self.assertEqual(bundle.manifest['storages'][slot]['anchor'],'writable')
        with self.prepare(bundle,dict(readonly=readonly,writable=x)) as program:
            program()
            np.testing.assert_array_equal(x,np.arange(7)*2)
        self.rewrite(lambda d:d['storages'][slot].update(anchor='readonly'))
        with self.assertRaisesRegex(ValueError,'writable public anchor'): ProgramBundle(self.directory)


if __name__=='__main__': unittest.main()
