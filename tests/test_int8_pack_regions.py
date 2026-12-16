from contextlib import contextmanager
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.int8_pack_regions import lower
from aks.sme_integer import SMEInt8Lowerer
from test_packed_traversal import make_kernel, schedule_for, target


@contextmanager
def candidate():
    original = SMEInt8Lowerer.pack
    def pack(l, operand, axis, base):
        result = lower(l, operand, axis, base)
        return original(l, operand, axis, base) if result is None else result
    with patch.object(SMEInt8Lowerer, 'pack', pack):
        yield


def evaluate(block, memory, strides, workspace, values=None):
    """Execute preparation only; dictionary addresses reject any source overread."""
    values = {} if values is None else values
    writes = {}
    def store(offset, data):
        for j, byte in enumerate(data):
            address = offset + j
            if not 0 <= address < len(workspace):
                raise AssertionError('workspace overrun')
            workspace[address] = byte & 255
            writes[address] = writes.get(address, 0) + 1
    def run(items):
        for ins in items:
            args = [values[v] for v in ins.args]
            op = ins.op
            if op == 'for':
                extent = ins.attrs['extent']
                extent = extent if isinstance(extent, int) else values[extent]
                for i in range(extent):
                    values[ins.attrs['iv']] = i
                    run(ins.body)
                continue
            if op == 'if':
                if args[0]: run(ins.body)
                continue
            if op == 'constant': result = ins.attrs['value']
            elif op == 'stride': result = strides[ins.attrs['slot']]
            elif op == 'load': result = memory[ins.attrs['input']][args[0]]
            elif op == 'pack_load16bytes': result = [memory[ins.attrs['input']][args[0]+j] for j in range(16)]
            elif op == 'shuffle16bytes': result = [(args[0]+args[1])[j] for j in ins.attrs['mask']]
            elif op == 'pack_store16bytes': store(args[0], args[1]); continue
            elif op == 'pack_store': store(args[0], [args[1]]); continue
            elif op == 'pack_copy4bytes':
                store(args[0], [memory[ins.attrs['input']][args[1]+j] for j in range(4)])
                continue
            elif op == 'add': result = args[0]+args[1]
            elif op == 'sub': result = args[0]-args[1]
            elif op == 'mul': result = args[0]*args[1]
            elif op == 'idiv': result = args[0]//args[1]
            elif op == 'rem': result = args[0]%args[1]
            elif op == 'eq': result = args[0]==args[1]
            elif op == 'lt': result = args[0]<args[1]
            elif op == 'gt': result = args[0]>args[1]
            elif op == 'and': result = args[0] and args[1]
            elif op == 'select': result = args[1] if args[0] else args[2]
            else: raise AssertionError('unhandled preparation operation '+op)
            values[ins.result] = result
    run(block)
    return writes


class Int8PackRegionTests(unittest.TestCase):
    def test_all_bytes_strides_padding_and_layouts(self):
        for bits in (128, 512, 2048):
            lanes = bits//32
            for layout in ('panel-major', 'tile-interleaved'):
                schedule = replace(schedule_for('i8', 2, lanes), packed_layout=layout)
                for shape in ((7, 9, 5), (17, 33, 19), (16, 17, 8)):
                    l = SMEInt8Lowerer(make_kernel(*shape, 'i8'), schedule, target(bits))
                    for axis, operand in enumerate(l.dot.args):
                        base = l.b_base if axis else 0
                        new = lower(l, operand, axis, base)
                        if new is None: continue
                        old = l.pack_scalar(operand, axis, base)
                        rows, cols = operand.shape
                        for sr, sc in ((cols, 1), (1, rows), (-cols, -1), (cols*2, 2), (0, 1)):
                            source = {i*sr+j*sc: (i*sr+j*sc)*37 % 256 for i in range(rows) for j in range(cols)}
                            strides = [0]*4; strides[axis*2:axis*2+2] = [sr, sc]
                            a = bytearray([165])*(l.b_base+l.b_bytes)
                            b = bytearray(a)
                            old_writes = evaluate(old, {axis: source}, strides, a)
                            new_writes = evaluate(new, {axis: source}, strides, b)
                            self.assertEqual(a, b, (bits, layout, shape, axis, sr, sc))
                            self.assertEqual(old_writes, new_writes)
                            self.assertTrue(all(n==1 for n in new_writes.values()))

    def test_both_emitters_and_preparation_validation(self):
        from llvmlite import binding
        from aks.preparation import validate_preparations
        for bits in (128, 512, 2048):
            for layout in ('panel-major', 'tile-interleaved'):
                schedule = replace(schedule_for('i8', 2, bits//32), packed_layout=layout)
                for options in ({}, {'panel_rows': bits//16}, {'panel_columns': bits//8},
                                {'cache_block': (bits//16, bits//8, 64)}):
                    selected = replace(schedule, **options)
                    with candidate():
                        p = lower_sme(make_kernel(17, 33, 19, 'i8'), selected, target(bits))
                    if not options: validate_preparations(p)
                    self.assertIn('aks_kernel', ArmCEmitter().emit(p))
                    binding.parse_assembly(ArmLLVMEmitter().emit(p)).verify()

    def test_aligned_grouped_and_half_sources_unchanged(self):
        for dtype, shape, grouped in (('i8',(32,64,128),False), ('i8',(17,33,19),True),
                                     ('f16',(17,33,19),False), ('bf16',(17,33,19),False)):
            graph = make_kernel(*shape, dtype, grouped=grouped)
            schedule = schedule_for(dtype)
            old = lower_sme(graph, schedule, target())
            with candidate(): new = lower_sme(graph, schedule, target())
            for emitter in (ArmCEmitter, ArmLLVMEmitter):
                self.assertEqual(emitter().emit(old), emitter().emit(new))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS')=='1', 'scheduled SME execution required')
class Int8PackRegionNativeTests(unittest.TestCase):
    def test_layouts_replay_and_workspace_guards(self):
        from aks import Target
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        with tempfile.TemporaryDirectory() as temporary:
            compiler = Compiler(cache_dir=Path(temporary)/'cache')
            lanes = Target.host().sme_bits//32
            rng = np.random.default_rng(11504)
            for shape in ((7,9,5), (17,33,19), (33,65,35)):
                m,n,k = shape
                a = rng.integers(-128,128,(m,k),dtype='i1')
                b = rng.integers(-128,128,(k,n),dtype='i1')
                for backend in ('c','llvm'):
                    for layout,options in (('panel-major',{}), ('tile-interleaved',{}),
                            ('tile-interleaved',{'panel_rows':2*lanes}),
                            ('tile-interleaved',{'panel_columns':4*lanes}),
                            ('tile-interleaved',{'cache_block':(2*lanes,4*lanes,64)})):
                        schedule=replace(schedule_for('i8',2,lanes),packed_layout=layout,**options)
                        graph=make_kernel(*shape,'i8')
                        old=compiler.build(graph,backend=backend,schedule=schedule)
                        with candidate(): new=compiler.build(graph,backend=backend,schedule=schedule)
                        self.assertEqual(old.workspace_bytes,new.workspace_bytes)
                        variants=((a,b),(a.T.copy().T,b.T.copy().T),(a[:,::-1],b[::-1]),
                                  (np.broadcast_to(a[:1],a.shape),b),(a*0,b))
                        for left,right in variants:
                            outputs=[]; workspaces=[]
                            for exe in (old,new):
                                out=guarded_empty((m,n),'i4'); work=guarded_empty((exe.workspace_bytes,),'u1')
                                work.array.fill(165)
                                exe(a=left,b=right,outputs=(out.array,),workspace=work.array)
                                out.check(); work.check()
                                np.testing.assert_array_equal(out.array,left.astype('i4')@right.astype('i4'))
                                outputs.append(out.array.copy()); workspaces.append(work.array.copy())
                            np.testing.assert_array_equal(outputs[0],outputs[1])
                            np.testing.assert_array_equal(workspaces[0],workspaces[1])


if __name__ == '__main__': unittest.main()
