"""Private snapshots can transpose into packed storage inside a consuming stream."""
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from aks import Buffer, input_tensor, jit, kernel, load_block, store_block
from aks.region_za_packing import snapshot
from test_auto_schedule import TARGET


def project(x: Buffer, b: Buffer, out: Buffer, count, precision='bf16', side=0):
    value = load_block(x, (0, 0), x.shape)
    for i in range(count):
        weight = load_block(b, (0, 0), b.shape)
        p = (value * .01).exp()
        total = p.sum(1, keepdims=True)
        if side == 0:
            value = p.cast(precision) @ weight
        elif side == 1:
            value = (weight @ p.cast(precision).T).T
        else:
            value = weight @ p.cast(precision)
        value = value + total * .001
    store_block(out, (0, 0), value)


@contextmanager
def previous():
    # Compact producer storage requires its ZA packing consumer.
    with patch('aks.consumer_packing.select_operands', return_value=None), \
            patch('aks.region_za_packing.snapshot', return_value=None):
        yield


class RegionZAPackingTests(unittest.TestCase):
    def test_only_contiguous_completed_private_storage(self):
        p = input_tensor('p', (17,33))
        driver = SimpleNamespace(target=TARGET,resident_matrices={},compact_operands={},materialized={p:(0,'f32')},
                                 completed_capture_effect=lambda token: False)
        self.assertEqual(snapshot(driver,p.cast('bf16'),0),(0,True))
        self.assertEqual(snapshot(driver,p.cast('bf16').T,1),(0,True))
        self.assertIsNone(snapshot(driver,p.cast('bf16'),1))
        self.assertIsNone(snapshot(driver,p[:,1:].cast('bf16'),0))
        self.assertIsNone(snapshot(driver,p.cast('f16').cast('bf16'),0))
        driver.resident_matrices = {p:True}
        self.assertIsNone(snapshot(driver,p.cast('bf16'),0))
        driver.resident_matrices = {}
        driver.target = replace(TARGET,sve_bits=128)
        self.assertIsNone(snapshot(driver,p.cast('bf16'),0))

    def test_one_stream_includes_packing_and_product(self):
        from aks.arm_pipeline import planned_arm_program
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from aks.auto_schedule import _default_schedule
        from aks.source_memory import buffer_input
        from test_auto_schedule import offline_compiler
        from test_region_sme import walk
        from llvmlite import binding
        for dtype in ('f16','bf16'):
            for side in (0,1,2):
                size = 17 if side == 2 else 33
                graph = kernel(project).trace(buffer_input('x',(17,33)),
                    buffer_input('b',(size,size),dtype),buffer_input('out',(17,33)),
                    input_tensor('count',(),'i32'),precision=dtype,side=side)
                schedule = _default_schedule(graph,compiler=offline_compiler(),target=TARGET,backend='llvm')
                with previous(): old = planned_arm_program(graph,'llvm',schedule,TARGET)
                new = planned_arm_program(graph,'llvm',schedule,TARGET)
                before = sum(i.op == 'arm_stream' for i in walk(old.body))
                after = sum(i.op == 'arm_stream' for i in walk(new.body))
                self.assertEqual(before,after)
                if side == 2:
                    self.assertEqual(ArmLLVMEmitter().emit(old),ArmLLVMEmitter().emit(new))
                else:
                    streams = [i for i in walk(new.body) if i.op == 'arm_stream']
                    self.assertTrue(any(any(j.op == 'arm_za_write_i32' for j in walk(i.body)) and
                        any(j.op == 'arm_mopa_'+dtype for j in walk(i.body)) for i in streams))
                ArmCEmitter().emit(new)
                binding.parse_assembly(ArmLLVMEmitter().emit(new)).verify()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1','LX2 compute job required')
class NativeRegionZAPackingTests(unittest.TestCase):
    def test_loops_tails_fresh_data_and_reference(self):
        from aks import bfloat16_dtype
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'za-pack')
        rng = np.random.default_rng(241221)
        for backend in ('llvm','c'):
            for dtype in ('f16','bf16'):
                storage = 'f2' if dtype == 'f16' else bfloat16_dtype()
                for m,k in ((5,15),(17,33),(32,64),(19,65)):
                    for side in (0,1,2):
                        size = m if side == 2 else k
                        x = rng.normal(0,.2,(m,k)).astype('f4')
                        b = rng.normal(0,.01,(size,size)).astype(storage)
                        count = np.array(0,'i4')
                        with ExitStack() as stack:
                            calls,outputs,owners = [],[],[]
                            for enabled in (False,True):
                                owner = np.full(m*k+32,12345,'f4')
                                out = owner[16:-16].reshape(m,k)
                                with nullcontext() if enabled else previous():
                                    entry = stack.enter_context(jit(project,compiler=compiler,backend=backend))
                                    call = stack.enter_context(entry.prepare(x,b,out,count,precision=dtype,side=side))
                                calls.append(call)
                                outputs.append(out)
                                owners.append(owner)
                            for trips in (0,1,3):
                                count[...] = trips
                                x[...] = rng.normal(0,.2,x.shape)
                                b[...] = rng.normal(0,.01,b.shape)
                                for call in calls: call()
                                np.testing.assert_array_equal(*outputs)
                                wanted = x.astype('f8')
                                for _ in range(trips):
                                    p = np.exp(wanted*.01)
                                    rounded = p.astype(storage).astype('f8')
                                    product = (rounded @ b.astype('f8') if side == 0 else
                                        (b.astype('f8') @ rounded.T).T if side == 1 else b.astype('f8') @ rounded)
                                    wanted = product+p.sum(1,keepdims=True)*.001
                                np.testing.assert_allclose(outputs[1],wanted,rtol=.01,atol=5e-5)
                                for owner in owners:
                                    np.testing.assert_array_equal(owner[:16],12345)
                                    np.testing.assert_array_equal(owner[-16:],12345)


if __name__ == '__main__':
    unittest.main()
