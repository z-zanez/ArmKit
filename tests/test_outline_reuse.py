"""Legality and default-policy coverage for emission-only helper sharing."""
from dataclasses import replace
import unittest
from aks import Kernel, Schedule, input_tensor
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.lowering import Instruction as I, LoopProgram, Value
from aks.outline_reuse import prepare, helpers
from aks.sme_outline import stream_regions


def stream(prefix, number, *, op='add', shared=False):
    x, c, y = (Value(prefix+n,'i64') for n in ('x','c','y'))
    return I('arm_stream',args=(x,),attrs={'shared_za':True} if shared else {},body=[
        I('constant',c,attrs={'value':number}),I(op,y,(x,c)),I('workspace_store',args=(c,y))])


def program(streams):
    return LoopProgram(Kernel('reuse_legality',input_tensor('unused',(1,))),Schedule(),
        [*[I('constant',s.args[0],attrs={'value':3}) for s in streams],*streams],
        stride_count=0,workspace_bytes=128)


class ReuseChecks(unittest.TestCase):
    def test_default_and_exact_constants(self):
        original=program([stream('a',0),stream('b',64)])
        changed=prepare(original)
        self.assertEqual(len(helpers(stream_regions(changed))[1]),1)
        self.assertEqual(prepare(original),changed)
        for cls in (ArmCEmitter,ArmLLVMEmitter):
            default=cls().emit(original)
            explicit=cls(); explicit.outline_reuse=True
            self.assertEqual(default,explicit.emit(original))
            disabled=cls(); disabled.outline_reuse=False
            self.assertNotEqual(default,disabled.emit(original))

    def test_different_operations_and_ownership(self):
        for other in (stream('b',64,op='sub'),stream('b',64,shared=True)):
            changed=prepare(program([stream('a',0),other]))
            self.assertEqual(len(helpers(stream_regions(changed))[1]),2)

    def test_signed_overflow_declines(self):
        original=program([stream('a',-(2**63)),stream('b',2**63-1)])
        self.assertEqual(prepare(original),original)

    def test_nested_while_boundary(self):
        streams=[stream('a',0),stream('b',64)]
        condition=Value('condition','bool')
        wrapper=I('while',args=(condition,),attrs={'condition_count':2},body=[
            streams[0],I('constant',condition,attrs={'value':False}),streams[1]])
        original=program(streams)
        original=replace(original,body=[*original.body[:-2],wrapper])
        changed=prepare(original)
        nested=changed.body[-1]
        self.assertEqual(nested.attrs['condition_count'],3)
        self.assertEqual(len(helpers(stream_regions(changed))[1]),1)
        self.assertEqual(nested.body[2].result,condition)

    def test_unknown_metadata_declines(self):
        a,b=stream('a',0),stream('b',64)
        a=replace(a,attrs={'opaque_metadata':object()})
        original=program([a,b])
        self.assertEqual(prepare(original),original)


if __name__=='__main__': unittest.main()
