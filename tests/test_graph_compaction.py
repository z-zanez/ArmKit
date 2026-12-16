"""Cross-stage placement preserves dependency and all-consumer lifetime proofs."""
import random
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.graph_preparation import _plan_graph_preparations
from graph_compaction_candidate import previous
from test_graph_storage import call
from test_graph_preparation import ancestors, dependency


def geometry(seed, count=6):
    rng = random.Random(seed)
    widths = tuple(rng.choice((7, 17, 33, 65, 129, 257)) for _ in range(count))
    edges = tuple((i, j) for i in range(count) for j in range(i+1, count) if rng.random() < .3)
    return widths, edges


def make_graph(compiler, pool, backend, seed, *, m=17, k=65, dtype='f32', native=True):
    widths, edges = geometry(seed)
    rng = np.random.default_rng(seed + 834)
    values = dict(x=rng.uniform(-.2, .2, (m, k)).astype('f4')[:, ::-1])
    calls = []
    for i, width in enumerate(widths):
        x = input_tensor('x', (m, k))
        operand = x if dtype == 'f32' else ((x * 32).cast('i8', rounding='nearest_even', saturate=True)
                                          if dtype == 'i8' else x.cast(dtype))
        name = 'w' + str(i)
        weight = input_tensor(name, (k, width), dtype)
        data = rng.uniform(-.2, .2, weight.shape)
        if dtype == 'i8': data = data * 32
        values[name] = data.astype(weight.dtype.numpy_name)[:, ::-1]
        kernel = Kernel('graph_compaction_' + str(i), operand @ weight)
        schedule = Schedule(matrix_engine='sme', output_layout='strided',
                            bf16_mode='sme-standard' if dtype=='bf16' else 'strict')
        exe = compiler.build(kernel, backend=backend, schedule=schedule, target=pool.target)
        if native:
            exe = exe.native(compiler)
        else:
            _, _, metadata = compiler._source(kernel, backend, schedule, pool.target)
            exe.metadata = dict(metadata=metadata)
        call = exe.prepare(**{n.attr('name'): values[n.attr('name')] for n in kernel.inputs})
        values['out' + str(i)] = call.outputs[0]
        calls.append(call)
    graph = pool.prepare_graph(calls, dependencies=edges, policy='ready' if native else 'auto',
                               **(dict(buffer_checks='native', dispatch='native') if native else {}))
    return graph, values


class GraphCompactionTests(unittest.TestCase):
    def test_random_lifetimes_preserve_capacity_dependencies_and_alignment(self):
        rng = random.Random(16832)
        improved = 0
        for _ in range(400):
            count = rng.randrange(3, 20)
            calls = tuple(call(str(rng.randrange(4)), rng.randrange(1, 15)*64) for _ in range(count))
            edges = tuple((i,j) for i in range(count) for j in range(i+1,count) if rng.random()<.25)
            deps = dependency(count, edges)
            old = _plan_graph_preparations(calls, deps, compact_storage=False)
            new = _plan_graph_preparations(calls, deps)
            self.assertLessEqual(new.workspace_bytes, old.workspace_bytes)
            self.assertEqual((new.dependencies,new.nodes),(old.dependencies,old.nodes))
            self.assertEqual(new, _plan_graph_preparations(calls, deps))
            if new.workspace_bytes == old.workspace_bytes:
                self.assertEqual(new,old)
            else:
                improved += 1
                self.assertEqual(new.to_dict()['version'],8)
            reach = ancestors(new.dependencies)
            nodes = {n:i for i,n in enumerate(new.nodes)}
            blocks = [(g.offset,g.size,nodes['prepare',i],{nodes['call',c] for c,_ in g.consumers})
                      for i,g in enumerate(new.groups)]
            blocks += [(dict(new.private_mappings[i])[64],c.workspace_bytes-64,nodes['call',i],{nodes['call',i]})
                       for i,c in enumerate(calls) if new.private_offsets[i] is not None]
            for i,(base,size,start,ends) in enumerate(blocks):
                self.assertEqual(base%64,0)
                self.assertLessEqual(base+size,new.workspace_bytes)
                for other,length,begin,finishes in blocks[:i]:
                    if max(base,other)<min(base+size,other+length):
                        self.assertTrue(ends<=reach[begin] or finishes<=reach[start])
        self.assertGreater(improved,0)

    def test_metadata_graphs_keep_originals_and_avoid_tensor_allocations(self):
        from test_graph_preparation import GraphPreparationInspectionTests
        fixture = GraphPreparationInspectionTests(); fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        improved = 0
        for seed in range(12):
            graph, _ = make_graph(fixture.compiler,fixture.pool,'llvm',seed,native=False)
            with previous(): old = graph.inspect_preparations()
            with patch('numpy.empty', side_effect=AssertionError('inspection allocated tensors')):
                new = graph.inspect_preparations()
            self.assertEqual(old._layout.dependencies,new._layout.dependencies)
            self.assertLessEqual(new.workspace_bytes,old.workspace_bytes)
            improved += new.workspace_bytes < old.workspace_bytes
        self.assertGreater(improved,0)

    def test_boundaries_and_zero_regions_retain_preceding_identity(self):
        for count in (2,129):
            calls = tuple(call(private=64+(i%5)*64) for i in range(count))
            deps = dependency(count)
            self.assertEqual(_plan_graph_preparations(calls,deps),
                             _plan_graph_preparations(calls,deps,compact_storage=False))
        calls = tuple(call(private=0) for _ in range(4))
        self.assertEqual(_plan_graph_preparations(calls,dependency(4)),
                         _plan_graph_preparations(calls,dependency(4),compact_storage=False))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','requires scheduled Arm execution')
class NativeGraphCompactionTests(unittest.TestCase):
    def test_windowed_compaction_preserves_export_and_replay(self):
        from aks import ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        from aks.graph_preparation import _inspect_graph_preparations, GraphPreparationPlan
        backend = os.environ['AKS_READ_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'graph-compaction-window'
        root.mkdir(parents=True,exist_ok=True)
        compiler = Compiler(cache_dir=root/'cache')
        with NativePool(2,compiler=compiler,placement='single-numa') as pool:
            original,values = make_graph(compiler,pool,backend,3)
            layout,programs = _inspect_graph_preparations(original,hoist_single=True,bounded_lookahead=True)
            self.assertEqual(layout.to_dict()['version'],8)
            self.assertGreater(layout.early_preparation_executions,0)
            self.assertTrue(any(g.ready_after for g in layout.groups))
            proof = GraphPreparationPlan(original,compiler,layout,programs)
            guard = guarded_empty((proof.workspace_bytes,),'u1')
            shared = proof.prepare(workspace=guard.array,buffer_checks='native',dispatch='native')
            original();expected = tuple(c.outputs[0].copy() for c in original.original_calls)
            shared();guard.check()
            path = root/'bundle'
            export_program(shared,path,bindings=values)
            with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('reload compiled')):
                bundle = ProgramBundle(path)
                self.assertEqual(bundle._preparation_layout,layout)
                with bundle.prepare(values,pool=pool,buffer_checks='native',dispatch='native') as loaded:
                    for _ in range(2):
                        values['x'] *= -.5
                        original();expected = tuple(c.outputs[0].copy() for c in original.original_calls)
                        loaded()
                        for call,wanted in zip(original.original_calls,expected):
                            np.testing.assert_array_equal(call.outputs[0],wanted)
            manifest = path/'program.json'
            before = manifest.read_bytes()
            for field in ('preparation_window','early_preparation_executions','storage_compaction'):
                data = json.loads(before)
                del data['shared_preparation']['layout'][field]
                manifest.write_text(json.dumps(data))
                try:
                    message = ('bounded preparation requires single-use hoisting'
                               if field=='early_preparation_executions' else 'layout differs')
                    with self.assertRaisesRegex(ValueError,message): ProgramBundle(path)
                finally:
                    manifest.write_bytes(before)
            (root/'report.json').write_text(json.dumps(dict(status='passed',layout=layout.to_dict()),indent=2)+'\n')

    def test_typed_replay_guards_exports_and_reconstruction(self):
        from aks import ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        from aks.graph_preparation import _inspect_graph_preparations, GraphPreparationPlan
        backend = os.environ['AKS_READ_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'graph-compaction'
        root.mkdir(parents=True,exist_ok=True)
        compiler = Compiler(cache_dir=root/'cache')
        records = []
        with NativePool(2,compiler=compiler,placement='single-numa') as pool:
            for dtype in ('f32','f16','bf16','i8'):
                for seed in (0,1,7):
                    original, values = make_graph(compiler,pool,backend,seed,dtype=dtype)
                    if dtype=='i8': self.assertTrue(np.any(values['w0']))
                    with previous(): old = original.inspect_preparations()
                    new = original.inspect_preparations()
                    self.assertLessEqual(new.workspace_bytes,old.workspace_bytes)
                    self.assertEqual(new._layout.dependencies,old._layout.dependencies)
                    guard = guarded_empty((new.workspace_bytes,),'u1')
                    candidate = new.prepare(workspace=guard.array,buffer_checks='native',dispatch='native')
                    for _ in range(3):
                        values['x'] *= -.75
                        original(); expected = tuple(c.outputs[0].copy() for c in original.original_calls)
                        guard.array.fill(0xA5)
                        candidate();guard.check()
                        for call,wanted in zip(original.original_calls,expected):
                            np.testing.assert_array_equal(call.outputs[0],wanted)
                    for name,proof in (('old',old),('new',new)):
                        path = root/(dtype+'-'+str(seed)+'-'+name)
                        shared = proof.prepare(buffer_checks='native',dispatch='native')
                        export_program(shared,path,bindings=values)
                        with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('reload compiled')):
                            bundle = ProgramBundle(path)
                            with bundle.prepare(values,pool=pool,buffer_checks='native',dispatch='native') as loaded:
                                loaded()
                                for call,wanted in zip(original.original_calls,expected):
                                    np.testing.assert_array_equal(call.outputs[0],wanted)
                        if name=='new' and new._layout.storage_compaction:
                            manifest = path/'program.json'
                            data = json.loads(manifest.read_text())
                            before = manifest.read_bytes()
                            data['shared_preparation']['layout']['groups'][0]['offset'] += 64
                            manifest.write_text(json.dumps(data))
                            try:
                                with self.assertRaisesRegex(ValueError,'layout differs'): ProgramBundle(path)
                            finally:
                                manifest.write_bytes(before)
                    records.append(dict(dtype=dtype,seed=seed,before=old.workspace_bytes,after=new.workspace_bytes,
                                        version=new.to_dict()['version']))
            # Existing single-use paths remain compatible alongside compaction.
            for bounded in (False,True):
                original,values = make_graph(compiler,pool,backend,0)
                layout,programs = _inspect_graph_preparations(original,hoist_single=True,bounded_lookahead=bounded)
                proof = GraphPreparationPlan(original,compiler,layout,programs)
                shared = proof.prepare(buffer_checks='native',dispatch='native')
                original();expected = tuple(c.outputs[0].copy() for c in original.original_calls)
                path = root/('early-'+str(bounded))
                export_program(shared,path,bindings=values)
                with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('reload compiled')):
                    with ProgramBundle(path).prepare(values,pool=pool) as loaded:
                        loaded()
                        for call,wanted in zip(original.original_calls,expected):
                            np.testing.assert_array_equal(call.outputs[0],wanted)
                records.append(dict(early=True,bounded=bounded,version=layout.to_dict()['version']))
        self.assertTrue(any(r['version']==8 for r in records))
        (root/'report.json').write_text(json.dumps(dict(status='passed',records=records),indent=2)+'\n')


if __name__ == '__main__': unittest.main()
