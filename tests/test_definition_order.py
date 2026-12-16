"""Cloned SSA definitions retain stable source identity across interpreters."""
from copy import deepcopy
import hashlib
import json
import os
import subprocess
import sys
from types import SimpleNamespace
import unittest

from aks.lowering import Instruction, Value
from aks.vector_phases import definitions, uses, walk


def fixture():
    iv,acc,result,update=(Value(name,dtype) for name,dtype in (
        ('i','i64'),('acc','vf32'),('result','vf32'),('update','vf32')))
    predicate=Value('predicate','vpred')
    initial=Value('initial','vf32')
    return [Instruction('reduce_group',args=(update,),attrs={
        'results':(result,),'initials':(initial,),'extent':4,'accs':(acc,),'iv':iv},
        body=[Instruction('arm_add',update,(predicate,acc,initial))])]


def fresh_factory():
    serial=0
    def fresh(dtype):
        nonlocal serial
        serial+=1
        return Value(f'fresh_{serial}',dtype)
    return fresh


def snapshot():
    from aks.column_export import clone
    from aks.native_bfloat import _clone
    from aks.arm import lower_sme
    from aks.arm_codegen import ArmCEmitter,ArmLLVMEmitter
    from llvmlite import binding
    from test_auto_schedule import TARGET
    from test_column_export_captures import graph,schedule

    result={}
    for name,block in (
        ('column',clone(fixture(),fresh_factory())),
        ('bfloat',_clone(fixture(),SimpleNamespace(value=fresh_factory()))[0])):
        result[name]=hashlib.sha256(repr(block).encode()).hexdigest()
    program=lower_sme(graph('bf16',3,7),schedule('bf16'),TARGET)
    for name,emitter in (('c',ArmCEmitter()),('llvm',ArmLLVMEmitter())):
        source=emitter.emit(program)
        if name=='llvm': binding.parse_assembly(source).verify()
        result[name]=hashlib.sha256(source.encode()).hexdigest()
    return result


class DefinitionOrderTests(unittest.TestCase):
    def test_clones_preserve_bindings_and_external_captures(self):
        from aks.column_export import clone
        from aks.native_bfloat import _clone
        original=fixture()
        before=deepcopy(original)
        original_defs={v for i in walk(original) for v in definitions(i)}
        external={v for i in walk(original) for v in uses(i)}-original_defs
        for copied in (clone(original,fresh_factory()),
                       _clone(original,SimpleNamespace(value=fresh_factory()))[0]):
            copied_defs={v for i in walk(copied) for v in definitions(i)}
            self.assertTrue(original_defs.isdisjoint(copied_defs))
            self.assertEqual(len(original_defs),len(copied_defs))
            self.assertEqual({v for i in walk(copied) for v in uses(i)}-copied_defs,external)
            loop=copied[0]
            self.assertEqual(loop.body[0].args[1],loop.attrs['accs'][0])
            self.assertEqual(loop.args[0],loop.body[0].result)
        self.assertEqual(original,before)

    def test_definition_order_ignores_attribute_insertion_order(self):
        ins=fixture()[0]
        reverse=Instruction(ins.op,ins.result,ins.args,dict(reversed(tuple(ins.attrs.items()))),ins.body)
        expected=(ins.attrs['iv'],*ins.attrs['accs'],*ins.attrs['results'])
        self.assertEqual(tuple(definitions(ins)),expected)
        self.assertEqual(tuple(definitions(reverse)),expected)

    def test_sources_and_clone_names_match_across_hash_seeds(self):
        results=[]
        for seed in ('1','7','42','271828'):
            completed=subprocess.run([sys.executable,'-B','-c',
                'import json; from test_definition_order import snapshot; print(json.dumps(snapshot(),sort_keys=True))'],
                env=dict(os.environ,PYTHONHASHSEED=seed),capture_output=True,text=True,check=True,timeout=120)
            results.append(json.loads(completed.stdout))
        for key in results[0]:
            self.assertEqual(len({r[key] for r in results}),1,(key,results))


if __name__=='__main__':
    unittest.main()
