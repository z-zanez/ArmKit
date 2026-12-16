import unittest

from aks.atomic_memory import AtomicBuffer, BufferRef
from aks.indirect_streams import loop_hints
from aks.lowering import Instruction, Value


class IndirectReadAheadTests(unittest.TestCase):
    def test_multiple_checked_streams_and_cache_threshold(self):
        position = Value('pos', 'i64')
        key = Value('key', 'i32')
        index = Value('index', 'i64')
        body = [Instruction('reference_read',key,(position,),{'input':0}),
                Instruction('cast',index,(key,))]
        refs = {BufferRef('input',0):AtomicBuffer('i32',16384,True,False)}
        for slot in (1,2,3):
            refs[BufferRef('input',slot)] = AtomicBuffer('f64',16384,True,False)
            body.append(Instruction('reference_read',Value(f'x{slot}','f64'),(index,),{'input':slot}))
        plan = loop_hints(body,refs,384*1024)
        self.assertEqual(list(plan),[id(body[-1])])
        hint = plan[id(body[-1])]
        self.assertEqual((hint.position,hint.key,hint.limit,hint.ahead),(position,key,16384,64))
        self.assertFalse(loop_hints(body,refs,768*1024))
        self.assertFalse(loop_hints(body[:-1],refs,384*1024))
        self.assertFalse(loop_hints(body[1:],refs,384*1024))
