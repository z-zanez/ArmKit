from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks.grid_shared_compile import plan_shared_grid


class SharedPlanDiagnosticTests(unittest.TestCase):
    def test_ineligible_budget_records_reason_without_lowering(self):
        for cache,count,reason in ((None,256,'cache'),(768<<10,1,'computation')):
            records=[]
            with patch('aks.grid_shared_compile.lower',side_effect=AssertionError('ineligible lowering')):
                result=plan_shared_grid(None,None,None,(count,),workers=32,
                    private_cache_bytes=cache,workspace_limit=1<<30,owner_local=True,diagnostics=records)
            self.assertIsNone(result)
            self.assertIn(reason,records[0]['reason'])

    def test_rejected_owner_preserves_global_fallback_and_selection(self):
        owner=SimpleNamespace(domain_axes=(1,),selection=lambda *a,**k:dict(selected=False,reason='packing work',avoided_packed_bytes=7))
        fallback=SimpleNamespace(domain_axes=(),selection=lambda *a,**k:dict(selected=True,reason=None,avoided_packed_bytes=19))
        options=dict(workers=2,private_cache_bytes=128,workspace_limit=4096,owner_local=True)
        records=[]
        with patch('aks.grid_shared_compile.lower',side_effect=[owner,fallback]) as lower:
            traced=plan_shared_grid(None,None,None,(16,8),**options,diagnostics=records)
            calls=lower.call_args_list
        with patch('aks.grid_shared_compile.lower',side_effect=[owner,fallback]) as lower:
            ordinary=plan_shared_grid(None,None,None,(16,8),**options)
            self.assertEqual(lower.call_args_list,calls)
        self.assertIs(traced,ordinary)
        self.assertEqual([r['selected'] for r in records],[False,True,False])
        self.assertEqual([r['attempt'] for r in records],
                         ['owner-local','global-fallback','partitioned-owner'])
        self.assertEqual(records[0]['avoided_packed_bytes'],7)

    def test_unsupported_lowering_preserves_reason_and_fallback(self):
        records=[]
        with patch('aks.grid_shared_compile.lower',side_effect=[NotImplementedError('unsupported producer'),None]):
            result=plan_shared_grid(None,None,None,(32,),workers=2,private_cache_bytes=128,
                workspace_limit=4096,owner_local=True,diagnostics=records)
        self.assertIsNone(result)
        self.assertEqual(records[0]['reason'],'unsupported producer')
        self.assertEqual(records[1]['reason'],'no eligible shared preparation')
