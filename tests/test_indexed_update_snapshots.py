"""Bounded value snapshots preserve ordered updates and private input ownership."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from aks import Kernel, Schedule, Target, arange, for_loop, gather, input_tensor, scatter
from aks.arm import lower_sve
from aks.indexed_reuse import indexed_update_values, merged_indexed_values
from aks.control_flow import loop_region


def make_kernel(rows, width, *, duplicate=False):
    x=input_tensor('x',(rows*width,))
    bias=input_tensor('bias',(width,))
    def step(i, state, b):
        lane=arange(width)%4 if duplicate else arange(width)
        at=(i+1)*width+lane
        updated=gather(state,at)*.5+gather(state,at-width)*.25+b
        return scatter(state,at,updated,mask=arange(width).ne(2))
    return Kernel('indexed_recurrence',for_loop(rows-1,x,step,captures=(bias,)))


class IndexedSnapshotTests(unittest.TestCase):
    def test_small_update_is_retained_and_lowers_workspace(self):
        graph=make_kernel(17,23)
        region=loop_region(graph.outputs[0])
        self.assertTrue(indexed_update_values(region.nodes,16))
        schedule=Schedule(matrix_engine='sve',tile=(1,16,1))
        target=Target('aarch64-linux-gnu',features=('sve',),sve_bits=512)
        new=lower_sve(graph,schedule,target)
        with patch('aks.indexed_reuse.indexed_update_values',side_effect=merged_indexed_values):
            old=lower_sve(graph,schedule,target)
        self.assertLess(new.workspace_bytes,old.workspace_bytes)

    def test_small_state_keeps_original_snapshot_policy(self):
        graph=make_kernel(2,23)
        region=loop_region(graph.outputs[0])
        self.assertEqual(indexed_update_values(region.nodes,16),merged_indexed_values(region.nodes,16))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','requires allocated SVE worker')
class NativeIndexedSnapshotTests(unittest.TestCase):
    def test_sibling_output_keeps_old_state(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        width, rows = 23, 17
        x = input_tensor('x', (rows*width,))
        def step(i, state, history):
            at = (i+1)*width+arange(width)
            values = gather(state,at)*.5+gather(state,at-width)*.25
            return scatter(state,at,values), state
        graph = Kernel('snapshot_observer',for_loop(rows-1,(x,x),step))
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'snapshot-observer')
        data = guarded_copy(np.linspace(-1,1,rows*width,dtype='float32'))
        expected = graph.interpret(x=data.array)
        for backend in ('c','llvm'):
            executable = compiler.build(graph,backend=backend)
            outputs = [guarded_empty(data.array.shape,'float32') for _ in range(2)]
            work = guarded_empty((executable.workspace_bytes,),'uint8')
            work.array.fill(173)
            executable.prepare(x=data.array,outputs=tuple(g.array for g in outputs),workspace=work.array)()
            for output, reference in zip(outputs,expected):
                np.testing.assert_array_equal(output.array.view('uint32'),reference.view('uint32'))
                output.check()
            data.check()
            work.check()

    def test_reshaped_state_and_captures_preserve_strided_order(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'reshape-copies')
        for shape in ((7,19),(3,7,5)):
            count=int(np.prod(shape))
            for dtype in ('float32','int32'):
                x=input_tensor('x',shape,'f32' if dtype=='float32' else 'i32')
                b=input_tensor('b',shape,x.dtype)
                result=for_loop(2,x.reshape((count,)),
                    lambda i,state,bias:state+bias,captures=(b.reshape((count,)),))
                graph=Kernel('reshaped_copies',result.reshape(shape))
                storage=guarded_copy(np.arange(count*2,dtype=dtype).reshape(shape[:-1]+(shape[-1]*2,)))
                for backend in ('c','llvm'):
                    executable=compiler.build(graph,backend=backend)
                    out=guarded_empty(shape,dtype)
                    work=guarded_empty((executable.workspace_bytes,),'uint8')
                    for view in (storage.array[...,::2],storage.array[...,::-2]):
                        before=storage.array.copy()
                        expected=graph.interpret(x=view,b=view)[0]
                        call=executable.prepare(x=view,b=view,outputs=(out.array,),workspace=work.array)
                        work.array.fill(173)
                        call()
                        np.testing.assert_array_equal(out.array,expected)
                        np.testing.assert_array_equal(storage.array,before)
                        for guarded in (storage,out,work):guarded.check()

    def test_replays_duplicate_indices_masks_and_guards(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler=Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'indexed-updates')
        for rows,width in ((2,7),(7,17),(37,29)):
            for duplicate in (False,True):
                graph=make_kernel(rows,width,duplicate=duplicate)
                original=np.linspace(-1,1,rows*width,dtype='float32')
                x=guarded_copy(original[::-1])
                bias=guarded_copy(np.linspace(-.1,.1,width,dtype='float32'))
                for backend in ('c','llvm'):
                    executable=compiler.build(graph,backend=backend)
                    out=guarded_empty((rows*width,),'float32')
                    work=guarded_empty((executable.workspace_bytes,),'uint8')
                    view=x.array[::-1]
                    call=executable.prepare(x=view,bias=bias.array,outputs=(out.array,),workspace=work.array)
                    for repeat in range(2):
                        x.array[:]=original[::-1]+np.float32(repeat)
                        before=x.array.copy()
                        expected=graph.interpret(x=view,bias=bias.array)[0]
                        work.array.fill(173)
                        call()
                        np.testing.assert_array_equal(out.array.view('uint32'),expected.view('uint32'))
                        np.testing.assert_array_equal(x.array,before)
                        for guarded in (x,bias,out,work):guarded.check()
