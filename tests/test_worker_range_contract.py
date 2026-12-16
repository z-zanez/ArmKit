import ctypes
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from aks.worker_range import WorkerRange


class WorkerRangeContract(unittest.TestCase):
    def test_coordinate_mask_preserves_valid_ids(self):
        for extent, mask in ((0, None), (1, 0), (3, 3), (16, 15), (19, 31), (2**31, None)):
            plan = WorkerRange((extent,), (-1,), (), 0)
            self.assertEqual(plan.coordinate_mask(0), mask)
            if mask is not None:
                self.assertTrue(all(i & mask == i for i in range(extent)))
                self.assertIn(f'& {mask}ULL', plan.c())
                self.assertIn(f'and i64 %q0, {mask}', plan.llvm())

    def test_only_later_nontrivial_coordinates_need_wrapping(self):
        plan = WorkerRange((1, 7, 3), (-1, -2, -3), (4,), 0)
        self.assertEqual(plan.coordinates(), [(21, None), (3, None), (1, 3)])

    @unittest.skipUnless(shutil.which('clang'), 'requires clang with opaque-pointer LLVM IR support')
    def test_offsets_empty_lanes_and_rebinding(self):
        from ctypes import POINTER, c_int32, c_uint32, c_int64, c_void_p
        plan = WorkerRange((3, 5), (-1, 0, -2), (4,), 64)
        c_body = """#include <stdint.h>
        static int aks_kernel(void **in,void **out,const int64_t *s,void *work) {
            *(int32_t*)work = *(int32_t*)in[0]*13 + *(int32_t*)in[2];
            *(int32_t*)out[0] = *(int32_t*)in[1] + *(int32_t*)work;
            return 0;
        }
        """
        ir_body = """define internal i32 @aks_kernel(ptr %in,ptr %out,ptr %strides,ptr %work) {
          %rowp = load ptr,ptr %in
          %row = load i32,ptr %rowp
          %vp = getelementptr ptr,ptr %in,i64 1
          %vpp = load ptr,ptr %vp
          %v = load i32,ptr %vpp
          %cp = getelementptr ptr,ptr %in,i64 2
          %cpp = load ptr,ptr %cp
          %col = load i32,ptr %cpp
          %x = mul i32 %row,13
          %y = add i32 %x,%col
          store i32 %y,ptr %work
          %z = add i32 %v,%y
          %op = load ptr,ptr %out
          store i32 %z,ptr %op
          ret i32 0
        }
        """
        with tempfile.TemporaryDirectory() as temp:
            for suffix, source in [('c', c_body+plan.c()), ('ll', ir_body+plan.llvm())]:
                with self.subTest(backend=suffix):
                    root = Path(temp)
                    path = root/('kernel.'+suffix)
                    path.write_text(source)
                    library = root/(suffix+'.so')
                    subprocess.run(['clang','-O2','-shared','-fPIC',str(path),'-o',str(library)],check=True)
                    worker = ctypes.CDLL(str(library)).armkit_run_worker
                    worker.argtypes = [POINTER(c_void_p), POINTER(c_void_p), POINTER(c_int64),
                                       c_void_p,c_uint32,c_uint32]
                    worker.restype = c_int32
                    for base, width in [(7,4), (-11,32)]:
                        value, out = c_int32(base), (c_int32*15)()
                        inputs = (c_void_p*1)(ctypes.addressof(value))
                        outputs = (c_void_p*1)(ctypes.addressof(out))
                        scratch = (ctypes.c_uint64*(8*width))()
                        for lane in range(width):
                            self.assertEqual(worker(inputs,outputs,None,scratch,lane,width),0)
                        self.assertEqual(list(out), [base+r*13+c for r in range(3) for c in range(5)])
                    self.assertEqual(worker(None,None,None,None,2,2),-1)
                    self.assertEqual(worker(None,None,None,None,31,32),0)
                    self.assertEqual(worker(None,None,None,None,0,32),-1)
                    run_range = ctypes.CDLL(str(library)).armkit_run_range
                    run_range.argtypes = [*worker.argtypes[:4], ctypes.c_uint64, ctypes.c_uint64]
                    run_range.restype = c_int32
                    for i in range(15):
                        out[i] = -999
                    self.assertEqual(run_range(None,None,None,None,15,15),0)
                    for first,last in ((15,16), (7,6), (2**64-1,2**64-1)):
                        self.assertEqual(run_range(inputs,outputs,None,scratch,first,last),-1)
                    self.assertEqual(run_range(inputs,outputs,None,None,3,9),-1)
                    self.assertEqual(run_range(inputs,outputs,None,scratch,3,9),0)
                    self.assertEqual(list(out), [base+(i//5)*13+i%5 if 3<=i<9 else -999 for i in range(15)])
                    for first,last in ((9,15), (0,3)):
                        self.assertEqual(run_range(inputs,outputs,None,scratch,first,last),0)
                    self.assertEqual(list(out), [base+r*13+c for r in range(3) for c in range(5)])
