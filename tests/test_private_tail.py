"""Masked tail origins preserve allocation and signed-index bounds."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from aks.private_contiguous import origin

class Evaluator:
    def __init__(self,lanes,first):self.lanes,self.first=lanes,first
    def const(self,body,value,*args):return value
    def cast(self,body,value,dtype):return value
    def expression(self,*args):return self.first
    def binary(self,body,op,a,b,dtype):
        return {'ge':lambda:a>=b,'le':lambda:a<=b,'and':lambda:a and b}[op]()

class PrivateTailTests(unittest.TestCase):
    def test_masked_origins_and_signed_limit(self):
        with patch('aks.private_contiguous._increments',return_value=SimpleNamespace(increment=lambda *args:1)),patch('aks.private_contiguous._safe_expression',return_value=True):
            for lanes in (4,8,16,32,64):
                for extent in (*range(1,34),2**31-1,2**31,2**31+31):
                    for first in {-2**31,-3,-1,0,1,extent-1,extent,2**31-lanes,2**31-lanes+1}:
                        result=origin(Evaluator(lanes,first),None,(),0,extent,[],masked_tail=True)
                        self.assertEqual(result,(first,0<=first<extent and first+lanes<=2**31))
                        if result[1]:
                            for lane in range(lanes):
                                index=first+lane
                                self.assertLess(index,2**31)
                                if index<extent:self.assertGreaterEqual(index,0)
    def test_empty_unknown_and_effectful_paths_reject(self):
        for extent,increment,safe in ((0,1,True),(17,2,True),(17,None,True),(17,1,False)):
            lowerer=Evaluator(16,0)
            with patch('aks.private_contiguous._increments',return_value=SimpleNamespace(increment=lambda *args:increment)),patch('aks.private_contiguous._safe_expression',return_value=safe),patch.object(lowerer,'expression',side_effect=AssertionError('evaluated rejected origin')):
                self.assertIsNone(origin(lowerer,None,(),0,extent,[],masked_tail=True))
