"""Forward/backward region resources, packing metadata and shared workers."""
from dataclasses import replace
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import ConfirmationPolicy, ProgramTuningDatabase, Schedule
from examples.reference_attention import plan_attention, plan_attention_backward, tune_attention, tune_attention_backward
from examples.reference_attention.attention_tuning import _attention_variants
from examples.reference_attention.attention_backward_tuning import _BackwardVariant
from examples.reference_attention.attention_backward import _fuse_backward_scores
from examples.reference_attention.attention_preparation import _with_attention_preparations
from examples.reference_attention.attention_workers import _base, _region_worker_alternatives
from aks.program_preparation import _PackingVariant
from aks.pool import NativePool
from aks.runtime import Compiler
from aks.tuning import _json
from test_attention import arrays, reference
from test_attention_backward import reference as backward_reference
from test_auto_schedule import TARGET
import test_attention


def variants(plan, compiler, values, outputs, pool):
    if hasattr(plan, 'forward'):
        base = (_BackwardVariant(plan,'regions'),)
        fused = _fuse_backward_scores(plan,compiler)
        if fused is not plan: base += (_BackwardVariant(fused,'regions'),)
    else:
        base = _attention_variants(plan,'regions',compiler)
    original = _with_attention_preparations(base,values,outputs)
    return original, _region_worker_alternatives(original,values,outputs,pool)


class AttentionWorkerTests(unittest.TestCase):
    def setUp(self):
        fixture = test_attention.AttentionTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.compiler = fixture.compiler
        self.pool = SimpleNamespace(_handle=SimpleNamespace(aks_pool_view_create=object()))
        self.shapes = ((65,7),(97,7),(97,5))
        self.values = dict(zip(('q','k','v'),arrays(self.shapes)))

    def test_joint_choices_preserve_tiles_schedules_and_recompute_storage(self):
        for dtype in ('f32','f16','bf16'):
            options = {} if dtype!='bf16' else {'matrix_schedule':Schedule(matrix_engine='sme',
                output_layout='strided',bf16_mode='sme-standard')}
            plan = plan_attention(*self.shapes,compiler=self.compiler,target=TARGET,workers=4,
                                  parallelism='regions',tile=(16,32),dtype=dtype,**options)
            values = {n:a.astype(plan.dtype.numpy_name) for n,a in self.values.items()}
            backward = plan_attention_backward(plan,compiler=self.compiler)
            for p in (plan,backward):
                inputs = values if p is plan else dict(values,output=np.ones(plan.output_shape,'f4'),
                    logsumexp=np.ones(plan.lse_shape,'f4'),gradient=np.ones(plan.output_shape,'f4'))
                with (patch('numpy.empty',side_effect=AssertionError('planner allocated')),
                      patch('subprocess.run',side_effect=AssertionError('planner compiled'))):
                    original, choices = variants(p,self.compiler,inputs,None,self.pool)
                self.assertIs(choices[0],original[0])
                self.assertTrue(set(map(lambda v:_json(v.to_dict()),original)) <=
                                set(map(lambda v:_json(v.to_dict()),choices)))
                self.assertEqual(len({_json(v.to_dict()) for v in choices}),len(choices))
                self.assertLessEqual(len(choices)-len(original),4)
                self.assertEqual({_base(v).plan.workers for v in choices[:8]},{1,2,4})
                for v in choices:
                    b = _base(v)
                    if b.plan.workers==4: continue
                    same = next(o for o in original if type(o)==type(v) and _base(o).plan.kernels==b.plan.kernels)
                    self.assertLess(v.workspace_bytes,same.workspace_bytes)
                    f = b.plan.forward if hasattr(b.plan,'forward') else b.plan
                    self.assertEqual(f.tile,plan.tile)
                    self.assertEqual(f.scale,plan.scale)
                    self.assertEqual(b.plan.kernels,_base(same).plan.kernels)
                    if isinstance(v,_PackingVariant):
                        count = sum(b.plan.region_counts) if hasattr(b.plan,'forward') else b.plan.region_count
                        self.assertEqual(len(v.preparation.members),count)
                        self.assertEqual(v.packing_offset,(b.workspace_bytes+63)//64*64)

    def test_legacy_inner_parallel_and_confirmation_index(self):
        for parallelism, execution in (('tiles','graph'),('tiles','loop'),('regions','regions')):
            plan = plan_attention(*self.shapes,compiler=self.compiler,target=TARGET,workers=4,
                                  parallelism=parallelism,tile=(16,32))
            original = _with_attention_preparations(_attention_variants(plan,execution,self.compiler),self.values,None)
            if parallelism=='tiles':
                self.assertEqual(_region_worker_alternatives(original,self.values,None,self.pool),original)
            else:
                selected = _region_worker_alternatives(original,self.values,None,self.pool,reference_index=1)
                self.assertEqual(selected[:2],original[:2])
            self.assertEqual(_region_worker_alternatives(original,self.values,None,None),original)
            legacy = SimpleNamespace(_handle=SimpleNamespace())
            self.assertEqual(_region_worker_alternatives(original,self.values,None,legacy),original)

    def test_uneven_budgets_and_underfilled_regions(self):
        for workers in (1, 2, 3, 5, 8):
            for shapes in (self.shapes, ((3,7),(5,7),(5,5))):
                plan = plan_attention(*shapes,compiler=self.compiler,target=TARGET,workers=workers,
                                      parallelism='regions',tile=(16,32))
                values = dict(zip(('q','k','v'),arrays(shapes)))
                for p in (plan,plan_attention_backward(plan,compiler=self.compiler)):
                    inputs = values if p is plan else dict(values,output=np.ones(plan.output_shape,'f4'),
                        logsumexp=np.ones(plan.lse_shape,'f4'),gradient=np.ones(plan.output_shape,'f4'))
                    original, choices = variants(p,self.compiler,inputs,None,self.pool)
                    self.assertIs(choices[0],original[0])
                    self.assertLessEqual(len(choices)-len(original),4)
                    self.assertEqual(len({_json(v.to_dict()) for v in choices}),len(choices))
                    expected = {workers} | {n for n in (workers//2,workers//4) if n >= 1}
                    self.assertEqual({_base(v).plan.workers for v in choices},expected)
                    for v in choices:
                        b = _base(v)
                        same = next(o for o in original if type(o)==type(v)
                                    and _base(o).plan.kernels==b.plan.kernels)
                        self.assertLessEqual(b.workspace_bytes,_base(same).workspace_bytes)
                        if shapes[0][0] == 3:
                            self.assertEqual(b.workspace_bytes,_base(same).workspace_bytes)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','scheduled Arm Attention resources required')
class NativeAttentionWorkerTests(unittest.TestCase):
    def setUp(self):
        if len(os.sched_getaffinity(0))<4: self.skipTest('requires four CPUs')
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.compiler = Compiler(cache_dir=self.root/'cache')
        self.pool = NativePool(4,compiler=self.compiler)
        self.addCleanup(self.pool.close)

    def test_forward_backward_precision_resources_and_cache(self):
        shapes = ((1,33,7),(2,49,7),(49,5))
        for backend in ('c','llvm'):
            for dtype in ('f32','f16','bf16'):
                options = {} if dtype!='bf16' else {'matrix_schedule':Schedule(matrix_engine='sme',
                    output_layout='strided',bf16_mode='sme-standard')}
                plan = plan_attention(*shapes,compiler=self.compiler,target=self.pool.target,workers=4,
                    backend=backend,dtype=dtype,tile=(16,16),parallelism='regions',masked=True,causal=True,**options)
                values = tuple(a[...,::-1] for a in arrays(shapes,plan.dtype.numpy_name))
                mask = np.ones((33,49),bool)[:,::-1]
                mask[0] = False
                saved = tuple(a.astype('f4') for a in reference(*values,plan.scale,mask,True))
                gradient = np.ones(plan.output_shape,'f4')[...,::-1]
                back = plan_attention_backward(plan,compiler=self.compiler)
                for backward in (False,True):
                    name = backend+'-'+dtype+('-backward' if backward else '-forward')
                    database = ProgramTuningDatabase(self.root/(name+'.sqlite'))
                    outputs = tuple(np.full(s,719,'f4')[...,::-1] for s in
                                    (shapes if backward else (plan.output_shape,plan.lse_shape)))
                    def search():
                        expected = (backward_reference(*values,gradient,plan.scale,mask,True) if backward
                                    else reference(*values,plan.scale,mask,True))
                        opts = dict(compiler=self.compiler,pool=self.pool,mask=mask,outputs=outputs,
                            reference=expected,rtol=2e-3,atol=2e-4,environment={'memory':'DDR','scope':'worker-correctness'},
                            database=database,rounds=2,repetitions=1,warmups=0,max_candidates=8,
                            policy=ConfirmationPolicy(reference_index=0,rounds=32),max_seconds=600)
                        return (tune_attention_backward(back,*values,*saved,gradient,**opts) if backward
                                else tune_attention(plan,*values,**opts))
                    tids = {p.name for p in Path('/proc/self/task').iterdir()}
                    result = search()
                    self.assertEqual(tids,{p.name for p in Path('/proc/self/task').iterdir()})
                    definitions = result.report['request']['variants']
                    workers = set()
                    for row,definition in zip(result.report['candidates'],definitions):
                        if row['status']!='measured': continue
                        d = definition['definition']
                        workers.add(d.get('base',d)['workers'])
                    self.assertEqual(workers,{1,2,4})
                    for out in outputs: np.testing.assert_array_equal(out,719)
                    if os.environ.get('AKS_TEST_ARTIFACTS'):
                        path = Path(os.environ['AKS_TEST_ARTIFACTS'])/'attention-workers'
                        path.mkdir(parents=True,exist_ok=True)
                        result.save(path/(name+'.json'))
                    with patch('aks.native_timing.NativeTimer',side_effect=AssertionError('cache retimed')):
                        hit = search()
                    self.assertTrue(hit.reused)
                    self.assertEqual(hit.call.graph.pool.cpus,self.pool.cpus[:_base(hit.configuration).plan.workers])
                    with self.pool.trace() as trace:
                        actual = hit.call()
                    expected = (backward_reference(*values,gradient,plan.scale,mask,True) if backward
                                else reference(*values,plan.scale,mask,True))
                    for a,b in zip(actual,expected): np.testing.assert_allclose(a,b,rtol=2e-3,atol=2e-4)
                    self.assertTrue(trace.records)
                    allowed = {w['tid'] for w in hit.call.graph.pool.workers}
                    self.assertTrue({r['tid'] for r in trace.records}<=allowed)
                    print('ATTENTION_WORKER_PASS',name,_base(hit.configuration).plan.workers,flush=True)

    def test_reduced_packing_workspace_canaries_and_input_replay(self):
        shapes = ((65,7),(97,7),(97,5))
        for backend in ('c','llvm'):
            plan = plan_attention(*shapes,compiler=self.compiler,target=self.pool.target,workers=4,
                                  backend=backend,tile=(16,16),parallelism='regions',masked=True)
            values = dict(zip(('q','k','v'),arrays(shapes)))
            values['mask'] = np.ones((65,97),bool)
            saved = tuple(a.astype('f4') for a in reference(values['q'],values['k'],values['v'],plan.scale,values['mask']))
            backward = plan_attention_backward(plan,compiler=self.compiler)
            for p in (plan,backward):
                inputs = values if p is plan else dict(values,output=saved[0],logsumexp=saved[1],
                                                       gradient=np.ones(plan.output_shape,'f4'))
                outputs = tuple(np.empty(s,'f4') for s in ((plan.output_shape,plan.lse_shape) if p is plan else shapes))
                _, choices = variants(p,self.compiler,inputs,outputs,self.pool)
                candidate = next(v for v in choices if isinstance(v,_PackingVariant) and _base(v).plan.workers==1)
                storage = np.full(candidate.workspace_bytes+128,165,'u1')
                call = candidate.prepare(self.compiler,self.pool,inputs,outputs,storage[64:-64])
                for _ in range(2):
                    actual = call()
                    expected = (reference(values['q'],values['k'],values['v'],plan.scale,values['mask']) if p is plan
                        else backward_reference(values['q'],values['k'],values['v'],inputs['gradient'],plan.scale,values['mask']))
                    for a,b in zip(actual,expected): np.testing.assert_allclose(a,b,rtol=2e-3,atol=2e-4)
                    np.testing.assert_array_equal(storage[:64],165)
                    np.testing.assert_array_equal(storage[-64:],165)
                    values['q'] *= .5
                    values['mask'][0] = False
                    for a,b in zip(saved,reference(values['q'],values['k'],values['v'],plan.scale,values['mask'])): a[...] = b
                self.assertEqual(len(call.graph.pool.cpus),1)
