"""Private transpose eligibility, state isolation, and snapshot semantics."""
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from aks import Buffer, Kernel, Schedule, constant_table, for_loop, input_tensor, jit, load_block, store_block
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from test_auto_schedule import TARGET
from test_region_sme import walk


def graph(m=32, k=64, n=32):
    a, b = input_tensor('a', (m,k)), input_tensor('b', (n,k))
    initial, count = input_tensor('initial', (m,n)), input_tensor('count', (), 'i32')
    return Kernel('retained_transpose', for_loop(count, initial,
        lambda i, value, left, right: value + left @ right.T, captures=(a,b)))


def snapshot(a: Buffer, b: Buffer, output: Buffer, count):
    accumulator = constant_table((0.0,)).broadcast_to((33,35))
    for i in range(count):
        left = load_block(a, (0,0), (33,63))
        right = load_block(b, (0,0), (35,63))
        store_block(a, (0,0), left * 0)
        accumulator = accumulator + left @ right.T
    store_block(output, (0,0), accumulator)


class RegionTransposeTests(unittest.TestCase):
    def test_eligible_shapes_and_vector_lengths(self):
        from llvmlite import binding
        for bits in (128,256,512):
            for shape in ((32,64,32),(33,63,35),(64,128,64)):
                target = replace(TARGET,sme_bits=bits,sve_bits=bits)
                program = lower_sme(graph(*shape), Schedule(matrix_engine='sme',
                    tile=(bits//16,bits//16,32),workspace_reuse=True,state_rotation=True),target)
                self.assertTrue(any(i.attrs.get('private_transpose') for i in walk(program.body)))
                operations = {i.op for i in walk(program.body)}
                self.assertIn('arm_za_workspace_load_horizontal', operations)
                self.assertIn('arm_za_workspace_store_vertical', operations)
                llvm = ArmLLVMEmitter().emit(program)
                binding.parse_assembly(llvm).verify()
                self.assertIn('llvm.aarch64.sme.ld1w.horiz', llvm)
                self.assertIn('llvm.aarch64.sme.st1w.vert', llvm)
                c = ArmCEmitter().emit(program)
                self.assertIn('svld1_hor_za32', c)
                self.assertIn('svst1_ver_za32', c)

    def test_grouped_transpose_stays_within_four_tiles(self):
        for bits in (128, 256, 512):
            lanes = bits // 32
            for rows in (lanes, lanes + 1, 2 * lanes + 1, 4 * lanes, 5 * lanes + 1):
                program = lower_sme(graph(rows, 4 * lanes, 4 * lanes),
                    Schedule(matrix_engine='sme', tile=(2 * lanes, 2 * lanes, 32),
                             workspace_reuse=True),
                    replace(TARGET, sme_bits=bits, sve_bits=bits))
                transfers = [i for i in walk(program.body)
                             if i.op.startswith('arm_za_workspace_')]
                self.assertTrue(transfers)
                self.assertTrue(all(0 <= i.attrs['tile'] < 4 for i in transfers))

    def test_equal_height_exports_share_a_traversal(self):
        for bits in (128, 256, 512):
            lanes = bits // 32
            for height in (lanes, lanes + 1, 2 * lanes + 1, 4 * lanes, 5 * lanes + 1):
                program = lower_sme(graph(4 * lanes, 4 * lanes, height),
                    Schedule(matrix_engine='sme', tile=(2 * lanes, 2 * lanes, 32),
                             workspace_reuse=True),
                    replace(TARGET, sme_bits=bits, sve_bits=bits))
                regions = [i for i in walk(program.body) if i.attrs.get('private_transpose')]
                self.assertTrue(regions)
                found_group = False
                for region in regions:
                    for loop in walk(region.body):
                        stores = [i for i in loop.body
                                  if i.op == 'arm_za_workspace_store_vertical']
                        if not stores:
                            continue
                        self.assertEqual(loop.op, 'for')
                        self.assertLessEqual(loop.attrs['extent'], lanes)
                        self.assertEqual(len({i.attrs['tile'] for i in stores}), len(stores))
                        self.assertTrue(all(i.args[2] == loop.attrs['iv'] for i in stores))
                        if len(stores) > 1:
                            found_group = True
                            self.assertEqual(loop.attrs['extent'], lanes)
                if height >= 2 * lanes:
                    self.assertTrue(found_group)

    def test_fallback_and_existing_workspace(self):
        for shape in ((5,7,9),(16,16,16),(32,64,32),(33,63,35)):
            value = graph(*shape)
            schedule = Schedule(matrix_engine='sme', workspace_reuse=True,state_rotation=True)
            with patch('aks.region_transpose.lower', return_value=None):
                old = lower_sme(value,schedule,TARGET)
            new = lower_sme(value,schedule,TARGET)
            self.assertEqual(old.workspace_bytes,new.workspace_bytes)
            if max(shape) <= 16:
                self.assertFalse(any(i.attrs.get('private_transpose') for i in walk(new.body)))
        for bits in (128,256):
            program = lower_sme(graph(),Schedule(matrix_engine='sme'),
                replace(TARGET,sve_bits=bits))
            self.assertFalse(any(i.attrs.get('private_transpose') for i in walk(program.body)))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1','LX2 allocation required')
class NativeRegionTransposeTests(unittest.TestCase):
    def test_runtime_trips_fresh_inputs_and_workspace_guards(self):
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'transpose-replay')
        rng = np.random.default_rng(228)
        for backend in ('c','llvm'):
            value = graph(33,63,35)
            exe = compiler.build(value,backend=backend,schedule=Schedule(matrix_engine='sme',
                workspace_reuse=True,state_rotation=True))
            a,b = rng.normal(0,.1,(33,63)).astype('f4'),rng.normal(0,.1,(35,63)).astype('f4')
            initial = rng.normal(0,.1,(33,35)).astype('f4')
            owner = np.full(exe.workspace_bytes+128,165,'u1')
            for count in (-1,0,1,4):
                for sign in (1,-1):
                    aa = sign*a
                    got, = exe(a=aa,b=b,initial=initial,count=np.array(count,'i4'),workspace=owner[64:-64])
                    expected = initial.astype('f8')+max(count,0)*(aa.astype('f8')@b.astype('f8').T)
                    np.testing.assert_allclose(got,expected,rtol=3e-5,atol=1e-6)
                    np.testing.assert_array_equal(owner[:64],165)
                    np.testing.assert_array_equal(owner[-64:],165)

    def test_snapshot_survives_public_write(self):
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'private-transpose')
        for backend in ('c','llvm'):
            with jit(snapshot,compiler=compiler,backend=backend) as entry:
                a, b = np.ones((33,63),'f4'), np.ones((35,63),'f4')
                output = np.empty((33,35),'f4')
                count = np.array(3,'i4')
                with entry.prepare(a,b,output,count) as call:
                    for trips in (0,1,3):
                        for value in (1,-2):
                            a.fill(value)
                            output.fill(np.nan)
                            count[...] = trips
                            call()
                            np.testing.assert_array_equal(output,63*value if trips else 0)
                            np.testing.assert_array_equal(a,0 if trips else value)


if __name__ == '__main__':
    unittest.main()


class TransposedRhsLayoutTests(unittest.TestCase):
    def test_only_closed_right_operand_can_change_layout(self):
        from types import SimpleNamespace
        from aks.region_transpose import consumer_panel_width
        a, b = input_tensor('a', (80, 48)), input_tensor('b', (96, 48))
        rhs = b.T
        product = a @ rhs
        driver = SimpleNamespace(automatic_blocks=True, target=SimpleNamespace(sme_bits=512),
                                 block_plan=SimpleNamespace(policy=SimpleNamespace(reuse='auto')),
                                 packing_outputs=set(), fp32_panel_operands={},
                                 packing_consumers={rhs: {product}})
        self.assertEqual(consumer_panel_width(driver, rhs), 32)
        driver.packing_outputs.add(rhs)
        self.assertIsNone(consumer_panel_width(driver, rhs))
        driver.packing_outputs.clear()
        driver.packing_consumers[rhs].add(rhs.sum(0))
        self.assertIsNone(consumer_panel_width(driver, rhs))
        driver.packing_consumers[rhs] = {product}
        driver.block_plan.policy.reuse = 'none'
        self.assertIsNone(consumer_panel_width(driver, rhs))
