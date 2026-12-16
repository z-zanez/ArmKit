"""Full-domain proposals respect explicit tiles and target vector geometry."""
import unittest
from unittest.mock import patch
from aks import ExecutionResources,TensorType,jit
from test_candidate_plan_reuse import compiler
from test_auto_schedule import TARGET
from test_half_logical_selection import blocked,left_launch


class FullReductionProposalTests(unittest.TestCase):
    def proposals(self, extent, dtype, **fixed):
        types=(TensorType((8,640,extent),'f32'),TensorType((8,extent,128),dtype),
               TensorType((8,640,128),'f32'))
        captured=[]
        def select(fn,ranked,anchor,*,alternatives=()):
            captured.extend(row[2] for row in alternatives)
            return anchor[2],True
        with jit(blocked,compiler=compiler(),backend='llvm',
                 resources=ExecutionResources(TARGET,32,768<<10)) as fn, \
                patch('aks.logical_half_selection.select',side_effect=select) as chooser:
            schema=fn[left_launch]._bind_for_grid(types,dict(precision=dtype,**fixed),artifact=True)[2]
        return captured,chooser.call_count,dict(schema)

    def test_extents_and_alignment_follow_metadata(self):
        grain=2*(TARGET.sme_bits//32)
        for dtype in ('f16','bf16'):
            for extent in (768,769,1031):
                with self.subTest(dtype=dtype,extent=extent):
                    proposals,calls,_=self.proposals(extent,dtype)
                    self.assertEqual(calls,1)
                    self.assertTrue(proposals)
                    self.assertLessEqual(len(proposals),4)
                    self.assertEqual({p['reduction'] for p in proposals},
                                     {extent,((extent+grain-1)//grain)*grain})
                    self.assertTrue(all(p['rows']%grain==0 for p in proposals))

    def test_explicit_reduction_disables_full_domain_proposals(self):
        proposals,calls,schema=self.proposals(769,'bf16',reduction=96)
        self.assertEqual(calls,1)
        self.assertEqual(proposals,[])
        self.assertEqual(schema['reduction'],('int',96))
        proposals,calls,schema=self.proposals(769,'bf16',rows=17,reduction=29)
        self.assertEqual(calls,0)
        self.assertEqual(proposals,[])
        self.assertEqual(schema['rows'],('int',17))
        self.assertEqual(schema['reduction'],('int',29))

    def test_explicit_parallel_extent_is_preserved_in_every_proposal(self):
        proposals,calls,schema=self.proposals(769,'f16',rows=17)
        self.assertEqual(calls,1)
        self.assertTrue(proposals)
        self.assertTrue(all(p['rows']==17 for p in proposals))
        self.assertEqual(schema['rows'],('int',17))


if __name__=='__main__':unittest.main()
