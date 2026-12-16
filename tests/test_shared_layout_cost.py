"""Joint representation and shared-conversion costs use proven write epochs."""
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, input_tensor
from aks.composition_layout import _column_export_candidates
from aks.composition_preparation import _inspect_composition_preparations
from aks.layout_cost import refine_layout, relayout
from aks.representation_work import representation_work
from aks.tuning import _composition_plan
from test_auto_schedule import TARGET, offline_compiler
from test_composition import samples
from test_composition_layout import config


def fixture(kind='mixed', shape=(65, 64, 33, 17)):
    m, n, k, r = shape
    y = input_tensor('x', (m,k)) @ input_tensor('a', (k,n))
    z = input_tensor('u', (n,k)) @ input_tensor('v', (k,m))
    if kind == 'epilogue':
        y, z = y + input_tensor('bias', (n,)), z * .5
    outputs = []
    for name, value, rows, cols in (('y',y,m,n), ('z',z,n,m)):
        outputs.append(value @ input_tensor(name+'b', (cols,r)))
        for i in range(2):
            reader = input_tensor(name+str(i), (r+i,rows))
            outputs.append(value.T @ reader.T if kind == 'transpose' else reader @ value)
    if kind == 'public':
        outputs.append(y)
    graph = Kernel('shared_layout_'+kind, tuple(outputs))
    return graph, samples(graph)


def choices(graph, values, compiler, target, pool, backend='c'):
    original = config(backend=backend)
    plan = _composition_plan(original, compiler, graph, target, pool)
    initial = _column_export_candidates(plan, values, compiler=compiler)
    cost = refine_layout(plan, initial, values, compiler=compiler, shared=True)
    layouts = ((), initial, initial if cost is None else cost['layout'])
    configs = tuple(replace(original, partition=replace(original.partition,
        reuse_preparations=True, column_major=layout)) for layout in layouts)
    return configs, cost


class SharedLayoutCostTests(unittest.TestCase):
    def test_common_resource_vector_accounts_for_shared_conversions(self):
        compiler, pool = offline_compiler(), SimpleNamespace(cpus=(0,1))
        for backend in ('c','llvm'):
            for kind in ('mixed','epilogue','transpose'):
                graph, values = fixture(kind)
                base = _composition_plan(config(backend=backend), compiler, graph, TARGET, pool)
                seed = _column_export_candidates(base, values, compiler=compiler)
                with patch('numpy.empty', side_effect=AssertionError('planning allocated')), \
                     patch('subprocess.run', side_effect=AssertionError('planning compiled')):
                    self.assertIsNone(refine_layout(base, seed, values, compiler=compiler))
                    cost = refine_layout(base, seed, values, compiler=compiler, shared=True)
                self.assertIsNotNone(cost)
                self.assertTrue(cost['shared'])
                self.assertLess(cost['selected']['workspace_bytes'], cost['initial']['workspace_bytes'])
                self.assertLessEqual(cost['selected']['work']['production_bytes'], cost['initial']['work']['production_bytes'])
                self.assertLessEqual(cost['selected']['work']['preparation_executions'], cost['initial']['work']['preparation_executions'])
                selected = _column_export_candidates(base, values, compiler=compiler, alternatives=True)
                self.assertEqual(selected, (seed,))
                for layout, row in ((seed,cost['initial']), (cost['layout'],cost['selected'])):
                    actual = relayout(base,layout,compiler)
                    facts = _inspect_composition_preparations(actual, values, compiler=compiler, hoist_single=True)
                    self.assertEqual(row['workspace_bytes'], facts.workspace_bytes)
                    self.assertEqual(row['work'], representation_work(actual,facts,shared=True).to_dict())

    def test_unknown_facts_and_public_values_do_not_become_private_candidates(self):
        compiler, pool = offline_compiler(), SimpleNamespace(cpus=(0,1))
        graph, values = fixture('public')
        base = _composition_plan(config(),compiler,graph,TARGET,pool)
        seed = _column_export_candidates(base,values,compiler=compiler)
        self.assertFalse(set(seed) & set(base.output_ids))
        self.assertIsNone(refine_layout(base,seed,values,compiler=compiler,shared=True))
        graph,values = fixture()
        base = _composition_plan(config(),compiler,graph,TARGET,pool)
        seed = _column_export_candidates(base,values,compiler=compiler)
        with patch('aks.layout_cost._inspect_composition_preparations',side_effect=ValueError('unproved alias')):
            self.assertIsNone(refine_layout(base,seed,values,compiler=compiler,shared=True))

    def test_previous_nonshared_choice_has_priority_and_budget_stays_two(self):
        from test_layout_cost import fixture as original_fixture
        compiler,pool = offline_compiler(),SimpleNamespace(cpus=(0,1))
        graph,values = original_fixture()
        base = _composition_plan(config(),compiler,graph,TARGET,pool)
        seed = _column_export_candidates(base,values,compiler=compiler)
        raw = refine_layout(base,seed,values,compiler=compiler)
        self.assertIsNotNone(raw)
        self.assertEqual(_column_export_candidates(base,values,compiler=compiler,alternatives=True),
                         (seed,raw['layout']))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1','scheduled Arm execution required')
class NativeSharedLayoutCostTests(unittest.TestCase):
    def test_shared_graph_rebind_guards_exports_and_aliases(self):
        from aks import ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        from aks.tuning import _build_candidate
        compiler,backend = Compiler(),os.environ['AKS_LAYOUT_BACKEND']
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'shared-layout-cost'
        root.mkdir(parents=True,exist_ok=True)
        records=[]
        with NativePool(2,compiler=compiler,placement='single-numa') as pool:
            for shape in ((17,16,19,7),(65,64,33,17)):
                for kind in ('mixed','epilogue','transpose','public'):
                    graph,initial = fixture(kind,shape)
                    configs,cost = choices(graph,initial,compiler,pool.target,pool,backend)
                    ordinary = replace(configs[0],partition=replace(configs[0].partition,reuse_preparations=False))
                    old = _build_candidate(ordinary,compiler,graph,pool.target,pool,initial)
                    new = _build_candidate(configs[-1],compiler,graph,pool.target,pool,initial)
                    if cost is not None:
                        self.assertEqual(new.workspace_bytes,cost['selected']['workspace_bytes'])
                    scratch=guarded_empty((new.workspace_bytes,),'u1')
                    for layout in ('C','F','negative','alias'):
                        values={n:np.array(v,order='F' if layout=='F' else 'C') for n,v in initial.items()}
                        if layout=='negative': values={n:v[::-1] for n,v in values.items()}
                        if layout=='alias':
                            values['y1']=values['y0'][:1].repeat(values['y1'].shape[0],axis=0)
                            values['y0']=values['y1'][:values['y0'].shape[0]]
                        ref=old.prepare(**values)
                        call=new.prepare(**values,workspace=scratch.array,policy='ready',buffer_checks='native',dispatch='native')
                        for _ in range(2):
                            values['x'] *= .5
                            scratch.array.fill(173)
                            for actual,expected,oracle in zip(call(),ref(),graph.interpret(**values)):
                                np.testing.assert_allclose(actual,expected,rtol=8e-4,atol=3e-4)
                                np.testing.assert_allclose(actual,oracle,rtol=8e-4,atol=3e-4)
                            scratch.check()
                        bindings=dict(values,**{'out'+str(i):a for i,a in enumerate(call.outputs)})
                        path=root/(kind+'-'+str(shape[0])+'-'+layout)
                        export_program(call.graph,path,bindings=bindings)
                        with patch.object(Compiler,'_build_artifact',side_effect=AssertionError('reload compiled')):
                            with ProgramBundle(path).prepare(bindings,pool=pool) as loaded:
                                loaded()
                                for actual,expected in zip(call.outputs,ref()):
                                    np.testing.assert_allclose(actual,expected,rtol=8e-4,atol=3e-4)
                        records.append(dict(kind=kind,shape=shape,layout=layout,cost=cost,status='passed'))
        (root/'report.json').write_text(json.dumps(dict(status='passed',records=records),indent=2)+'\n')


if __name__=='__main__': unittest.main()
