"""Shared computed operands retain only the packed representation."""
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor, block_scaled_matmul, plan_schedules
from aks.composition import ExpressionPartition
from aks.composition_preparation import _inspect_composition_preparations
from aks.tuning import TuningConfig, _composition_plan, _inspect_candidate, _build_candidate
from test_auto_schedule import TARGET, offline_compiler


def case(dtype='f32',shape=(33,65,17),side='left',count=3,scaled=False,public=False):
    m,n,k = shape
    common_shape = (m,k) if side=='left' else (k,n)
    a = input_tensor('a',common_shape)
    bias = input_tensor('bias',(common_shape[1],))
    value = (a+bias).tanh()
    if dtype=='i8':
        value = (value*63).cast(dtype,rounding='nearest_even',saturate=True)
    elif dtype!='f32':
        value = value.cast(dtype)
    outputs = []
    for i in range(count):
        other = input_tensor('w'+str(i),(k,n) if side=='left' else (m,k),dtype)
        left,right = (value,other) if side=='left' else (other,value)
        if scaled:
            sa = input_tensor('sa'+str(i),((m+15)//16,(k+6)//7))
            sb = input_tensor('sb'+str(i),((k+6)//7,(n+15)//16))
            output = block_scaled_matmul(left,right,sa,sb,block=(16,16,7))
        else:
            output = left@right
        outputs.append(output)
    if public:
        outputs.append(value)
    kernel = Kernel('packed_fanout_'+dtype,tuple(outputs))
    rng = np.random.default_rng(1545)
    values = {node.attr('name'):(rng.integers(-3,4,node.shape) if node.dtype.value=='i8'
        else rng.uniform(-.1,.1,node.shape)).astype(node.dtype.numpy_name) for node in kernel.inputs}
    return kernel,values


def configuration(dtype,backend='llvm',*,fused=True,shared=True,**options):
    matrix = Schedule(matrix_engine='sme',tile=(16,32,32),output_layout='strided',
        bf16_mode='sme-standard' if dtype=='bf16' else 'strict',**options)
    vector = Schedule(matrix_engine='sve',tile=(1,32,1),output_layout='strided',workspace_reuse=True)
    return TuningConfig(matrix,backend,ExpressionPartition(vector,reuse_preparations=shared,_pack_fanout=fused))


def discover(compiler,target,pool,backend,kernel,values,dtype='f32',limit=1<<30):
    from aks.auto_schedule import _composition_alternatives
    base = plan_schedules(kernel,compiler=compiler,target=target,backend=backend,threads=len(pool.cpus),
        output_layout='strided',bf16_mode='sme-standard' if dtype=='bf16' else 'strict',workspace_limit=limit)
    return _composition_alternatives(base,kernel,compiler,target,pool,values)


def binaries(config,executable,call):
    from aks.runtime import file_hash
    from aks.tuning import _candidate_binaries
    return [dict(path=str(binary.library),sha256=file_hash(binary.library))
            for binary in _candidate_binaries(config,executable,call)]


class PackedFanoutTests(unittest.TestCase):
    def test_tight_budget_preserves_original_confirmation_reference(self):
        from aks.auto_schedule import SchedulePlan
        from aks.packed_fanout import packed_operand_alternatives
        compiler,pool = offline_compiler(),SimpleNamespace(cpus=(0,1))
        kernel,values = case('i8')
        candidate = configuration('i8')
        old = configuration('i8',fused=False)
        limit = _inspect_candidate(candidate,compiler,kernel,TARGET,pool,values).workspace_bytes
        reference = TuningConfig(Schedule())
        rows = [dict(configuration=reference.to_dict(),status='eligible'),
                dict(configuration=old.to_dict(),status='workspace-skipped')]
        found = packed_operand_alternatives(SchedulePlan(dict(candidates=rows,workspace_limit=limit)),
            kernel,compiler,TARGET,pool,values,None)
        self.assertEqual(found.configurations[0],reference)
        self.assertIn(candidate,found.configurations)

    def test_partition_roundtrip_and_rejection(self):
        for scratch in (False,True):
            for bounded in (False,True):
                config = configuration('f32')
                partition = replace(config.partition,_reuse_scratch=scratch,_bounded_preparation=bounded)
                self.assertEqual(partition.to_dict()['version'],7)
                self.assertEqual(ExpressionPartition.from_dict(partition.to_dict()),partition)
                self.assertEqual(TuningConfig.from_dict(replace(config,partition=partition).to_dict()).partition,partition)
        with self.assertRaises(ValueError):
            replace(partition,reuse_preparations=False)
        for key,value in (('operand_storage','unknown'),('reuse_preparations',False),('preparation_window','all')):
            data = dict(partition.to_dict(),**{key:value})
            with self.assertRaises(ValueError):
                ExpressionPartition.from_dict(data)

    def test_shared_regions_remove_full_producer_all_types(self):
        compiler,pool = offline_compiler(),SimpleNamespace(cpus=(0,1))
        for dtype,scaled in (('f32',False),('f16',False),('bf16',False),('i8',False),('i8',True)):
            for side in ('left','right'):
                kernel,values = case(dtype,side=side,scaled=scaled)
                for backend in ('c','llvm'):
                    config = configuration(dtype,backend)
                    old = _composition_plan(configuration(dtype,backend,fused=False),compiler,kernel,TARGET,pool)
                    new = _composition_plan(config,compiler,kernel,TARGET,pool)
                    self.assertEqual(len(old.stages),4)
                    self.assertEqual(len(new.stages),3)
                    self.assertFalse(new.intermediate_ids)
                    preflight = _inspect_composition_preparations(new,values,compiler=compiler,hoist_single=True)
                    self.assertEqual(preflight.saved_preparation_executions,2)
                    self.assertEqual(len(preflight.layout.groups),1)
                    self.assertLess(_inspect_candidate(config,compiler,kernel,TARGET,pool,values).workspace_bytes,
                        _inspect_candidate(configuration(dtype,backend,fused=False),compiler,kernel,TARGET,pool,values).workspace_bytes)

    def test_public_and_other_consumers_remain_materialized(self):
        from aks.sme_operand_fusion import shared_operands
        kernel,values = case(public=True)
        self.assertFalse(shared_operands(kernel))
        compiler,pool = offline_compiler(),SimpleNamespace(cpus=(0,1))
        for graph in (kernel,Kernel('reduction',(*kernel.outputs[:-1],kernel.outputs[-1].sum(1)))):
            self.assertFalse(shared_operands(graph))
            new = _composition_plan(configuration('f32'),compiler,graph,TARGET,pool)
            old = _composition_plan(configuration('f32',fused=False),compiler,graph,TARGET,pool)
            self.assertEqual(new.workspace_bytes,old.workspace_bytes)
            self.assertEqual([(s.kernel.digest,s.schedule,s.inputs,s.outputs) for s in new.stages],
                             [(s.kernel.digest,s.schedule,s.inputs,s.outputs) for s in old.stages])

    def test_automatic_candidates_are_bounded_and_budgeted(self):
        compiler,pool = offline_compiler(),SimpleNamespace(cpus=(0,1))
        kernel,values = case('i8')
        with patch('subprocess.run',side_effect=AssertionError('discovery compiled')), \
                patch('numpy.empty',side_effect=AssertionError('discovery allocated')):
            found = discover(compiler,TARGET,pool,'llvm',kernel,values,'i8')
        selected = [c for c in found.configurations if c.partition and c.partition._pack_fanout]
        self.assertTrue(selected)
        self.assertLessEqual(len(selected),2)
        self.assertEqual(len(found.configurations),len(set(found.configurations)))
        self.assertTrue(set(selected).issubset(found.configurations[:5]))
        for config in selected:
            cap = _inspect_candidate(config,compiler,kernel,TARGET,pool,values).workspace_bytes
            limited = discover(compiler,TARGET,pool,'llvm',kernel,values,'i8',cap-1)
            self.assertNotIn(config,limited.configurations)
        unknown = discover(compiler,TARGET,pool,'llvm',kernel,None,'i8')
        self.assertFalse(any(c.partition and c.partition._pack_fanout for c in unknown.configurations))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','scheduled SME execution required')
class NativePackedFanoutTests(unittest.TestCase):
    def test_automatic_search_cached_choice(self):
        from aks import TuningDatabase,tune_cached
        from aks.native_timing import NativeTimer
        from aks.pool import NativePool
        from aks.runtime import Compiler
        backend = os.environ['AKS_PACKED_FANOUT_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'packed-fanout-cache'
        root.mkdir(parents=True)
        compiler = Compiler()
        kernel,values = case('i8',(9,33,11))
        with NativePool(2,compiler=compiler,placement='single-numa') as pool:
            found = discover(compiler,pool.target,pool,backend,kernel,values,'i8')
            choices = tuple(c for c in found.configurations if c.partition and c.partition._pack_fanout)
            self.assertTrue(choices)
            limit = max(_inspect_candidate(c,compiler,kernel,pool.target,pool,values).workspace_bytes for c in choices)
            options = dict(compiler=compiler,pool=pool,target=pool.target,reference=kernel.interpret(**values),
                rtol=0,atol=0,workspace_limit=limit,workspace=np.empty(limit,'u1'),
                environment={'memory':'DDR','scope':'packed-fanout'},rounds=4,repetitions=4,warmups=1,objective='native')
            database = TuningDatabase(root/'choices.sqlite')
            result = tune_cached(kernel,values,choices,database=database,**options)
            result.save(root/'search.json')
            with patch.object(NativeTimer,'measure',side_effect=AssertionError('cache retimed')):
                hit = tune_cached(kernel,values,choices,database=database,**options)
            self.assertTrue(hit.reused)
            for actual,expected in zip(hit.call(),options['reference']):
                np.testing.assert_array_equal(actual,expected)
            (root/'report.json').write_text(json.dumps(dict(status='passed',backend=backend,
                configurations=[c.to_dict() for c in choices],reused=hit.reused),indent=2)+'\n')

    def test_rebind_replay_guards_and_export(self):
        from aks import ProgramBundle,export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        backend = os.environ['AKS_PACKED_FANOUT_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'packed-fanout'
        root.mkdir(parents=True)
        compiler,records = Compiler(),[]
        with NativePool(2,compiler=compiler,placement='single-numa') as pool:
            for dtype,scaled in (('f32',False),('f16',False),('bf16',False),('i8',False),('i8',True)):
                for side in ('left','right'):
                    for index,shape in enumerate(((33,65,17),(1,1,1),(33,65,0),(0,65,17))):
                        kernel,values = case(dtype,shape,side,scaled=scaled)
                        values = {n:v[...,::-1] for n,v in values.items()}
                        config = configuration(dtype,backend,k_pipeline=index==0,outline_tiles=index==0)
                        plan = _composition_plan(config,compiler,kernel,pool.target,pool)
                        if not shape[0] or not shape[2]:
                            executable = plan.build(compiler,pool=pool)
                        else:
                            executable = _build_candidate(config,compiler,kernel,pool.target,pool,values)
                        guards = [guarded_empty(node.shape,node.dtype.numpy_name) for node in kernel.outputs]
                        outputs = tuple(g.array[...,::-1] for g in guards)
                        workspace = guarded_empty((executable.workspace_bytes,),'u1')
                        call = executable.prepare(**values,outputs=outputs,workspace=workspace.array,
                            policy='ready',buffer_checks='native',dispatch='native')
                        def check():
                            expected = kernel.interpret(**values)
                            for actual,reference in zip(outputs,expected):
                                np.testing.assert_allclose(actual,reference,rtol=4e-3 if dtype=='bf16' else 5e-4,
                                    atol=4e-4,equal_nan=True)
                            for guard in (*guards,workspace): guard.check()
                        for _ in range(2):
                            values['bias'][...] *= -.5
                            workspace.array.fill(0xA5)
                            call();check()
                        if index==0:
                            bindings = dict(values,**{'out'+str(i):v for i,v in enumerate(outputs)})
                            directory = export_program(call.graph,root/(dtype+'-'+str(scaled)+'-'+side),bindings=bindings)
                            with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('reload compiled')):
                                with ProgramBundle(directory).prepare(bindings,pool=pool) as loaded:
                                    values['a'][...] *= -.5
                                    loaded();check()
                                changed = {n:np.ascontiguousarray(v) for n,v in values.items()}
                                rebound = executable.prepare(**changed,outputs=outputs,workspace=workspace.array,
                                    policy='ready',buffer_checks='native',dispatch='native')
                                values = changed
                                rebound();check()
                        records.append(dict(dtype=dtype,scaled=scaled,side=side,shape=shape,backend=backend,
                            workspace_bytes=executable.workspace_bytes,binaries=binaries(config,executable,call)))
                        (root/'partial.json').write_text(json.dumps(records,indent=2)+'\n')
        (root/'report.json').write_text(json.dumps(dict(status='passed',records=records),indent=2)+'\n')
