"""Execute emitted owner adapters with recording numerical stages."""
import ctypes as C
import itertools
import math
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from aks.grid_shared_domain import compile_domain
from aks.grid_shared_packing import SharedGridPacking
from aks.grid_partitioned_owner import partition
from aks.grid_launch import _GridStage,_GridPointer
from aks.pool import _Task
from aks.runtime import Compiler
from aks.testing import guarded_empty

@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS')=='1','scheduled Arm required')
class NativePartitionedAdapterTests(unittest.TestCase):
    def test_all_coordinates_and_private_offsets(self):
        root=Path(os.environ['AKS_TEST_ARTIFACTS'])/'partitioned-adapters'
        compiler=Compiler(cache_dir=root/'cache')
        callback_type=C.CFUNCTYPE(C.c_int,C.POINTER(C.c_void_p),C.POINTER(C.c_void_p),C.POINTER(C.c_int64),C.c_void_p)
        cases=[((9,3),(1,),0,4),((3,9),(0,),1,4),((5,3,7),(1,),0,2),
               ((3,9,5),(0,2),1,4),((7,5,3),(2,),1,2),
               ((12,3),(1,),0,4),((13,2),(1,),0,5),((14,2),(1,),0,5)]
        for grid,common,axis,parts in cases:
            trips=3;domain_bytes=trips*64;stride=domain_bytes+128
            read=NS(grid=tuple(grid[a] for a in common)+(trips,),axes=common,iteration=True,
                    trips=trips,bytes=64,base=0,layout=None)
            producer=NS(kernel=NS(inputs=tuple(range(len(common)+1)),outputs=()))
            consumer=NS(kernel=NS(inputs=tuple(range(len(grid))),outputs=()))
            plan=partition(SharedGridPacking(grid,(read,),(producer,),consumer,0,stride,common,domain_bytes),axis,parts)
            binary=compile_domain(plan,compiler)
            guard=guarded_empty((stride,),'u1');base=guard.array.ctypes.data
            prepared=[];computed=[];context={}
            def prepare(inputs,outputs,strides,workspace):
                coordinates=tuple(C.cast(inputs[i],C.POINTER(C.c_int32))[0] for i in range(len(common)+1))
                prepared.append((context['owner'],coordinates,int(workspace)-base))
                return 0
            def compute(inputs,outputs,strides,workspace):
                coordinates=tuple(C.cast(inputs[i],C.POINTER(C.c_int32))[0] for i in range(len(grid)))
                computed.append((context['owner'],coordinates,int(workspace)-base,int(inputs[len(grid)])-base))
                return 0
            callbacks=[callback_type(prepare),callback_type(compute)]
            retained=[];descriptors=[]
            for index,count in enumerate((len(common)+1,len(grid)+1)):
                pointers=(C.c_void_p*count)(*[0]*count)
                rules=(_GridPointer*count)(*[_GridPointer(0,i if i<count-index else -1) for i in range(count)])
                value=_Task(C.cast(callbacks[index],C.c_void_p),pointers,None,None,None)
                retained.extend((pointers,rules,value))
                descriptors.append(_GridStage(value,rules,count,None,0,0,None,0))
            stages=(_GridStage*2)(*descriptors)
            for owner in range(plan.domain_count):
                context['owner']=owner;number=C.c_int32(owner)
                inputs=(C.c_void_p*2)(C.addressof(stages),C.addressof(number))
                self.assertEqual(binary._call(inputs,None,None,base),0)
                guard.check()
            self.assertEqual(len(computed),math.prod(grid))
            self.assertEqual(sorted(row[1] for row in computed),list(itertools.product(*(range(n) for n in grid))))
            self.assertEqual(len(prepared),plan.domain_count*trips)
            for owner in range(plan.domain_count):
                identifier=owner//parts;expected={}
                for a in reversed(common):
                    expected[a]=identifier%grid[a];identifier//=grid[a]
                group=owner%parts;begin=group*grid[axis]//parts;end=(group+1)*grid[axis]//parts
                owned=[r for r in computed if r[0]==owner]
                self.assertTrue(owned)
                self.assertTrue(all(begin<=r[1][axis]<end and all(r[1][a]==v for a,v in expected.items()) for r in owned))
                self.assertTrue(all(r[2:]==(domain_bytes,0) for r in owned))
                snapshots=[r for r in prepared if r[0]==owner]
                self.assertEqual([r[1] for r in snapshots],[tuple(expected[a] for a in common)+(i,) for i in range(trips)])
                self.assertEqual([r[2] for r in snapshots],[i*64 for i in range(trips)])
