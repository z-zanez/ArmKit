"""Ordinary full reductions remain usable through inspection and tuning adapters."""
import unittest
from aks import ExecutionResources,TensorType,jit
from aks.grid_source_candidates import source_grid_candidates
from aks.logical_tile_plans import inspect_candidates
from aks.logical_tiles import rank
from test_auto_schedule import TARGET
from test_candidate_plan_reuse import compiler
from test_half_logical_selection import blocked,left_launch


class FullReductionCandidateTests(unittest.TestCase):
    def test_real_default_beyond_bounded_rank_survives_candidate_adapters(self):
        types=(TensorType((8,640,768),'f32'),TensorType((8,768,128),'bf16'),
               TensorType((8,640,128),'f32'))
        resources=ExecutionResources(TARGET,32,768<<10)
        with jit(blocked,compiler=compiler(),backend='llvm',resources=resources) as fn:
            entry=fn[left_launch]
            schema=entry._bind_for_grid(types,dict(precision='bf16'),artifact=True)[2]
            expected={name:value[1] for name,value in schema if name in ('rows','reduction')}
            self.assertEqual(expected,dict(rows=32,reduction=768))
            specs={name:fn.definition.signature.parameters[name].default for name in expected}
            ranked=rank(specs,dict(zip(('x','b','out'),(t.shape for t in types))),
                        lanes=TARGET.sme_bits//32,workers=32,cache_bytes=768<<10)
            self.assertNotIn(expected,[row['tiles'] for row in ranked])
            for limit in (1,3):
                with self.subTest(limit=limit):
                    report=inspect_candidates(entry,types,dict(precision='bf16'),limit=limit)
                    self.assertEqual(report['default_anchor'],
                                     dict(tiles=expected,policy='ordinary-entry-v1'))
                    self.assertEqual(report['considered'][0]['tiles'],expected)
                    self.assertEqual(report['candidates'][0]['tiles'],expected)
                    self.assertEqual(report['candidates'][0]['status'],'inspected')
                    self.assertLessEqual(len(report['candidates']),limit)
                    self.assertEqual(sum(row['tiles']==expected for row in report['considered']),1)
            candidates,report=source_grid_candidates(entry,types,dict(precision='bf16'),limit=1)
            self.assertEqual(candidates[0].tiles,expected)
            fixed=inspect_candidates(entry,types,dict(precision='bf16',**expected),limit=1)
            self.assertNotIn('default_anchor',fixed)
            self.assertEqual(fixed['candidates'][0]['tiles'],expected)


if __name__=='__main__':unittest.main()
