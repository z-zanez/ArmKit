"""Bound direct loads must not retain, read or write dead packing storage."""

from dataclasses import dataclass, replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.lowering import Instruction, Value
from aks.preparation import _compact_private_allocations, validate_preparations
from aks.preparation_direct import specialize_direct_preparations
from aks.preparation_lowering import _relocate
from test_preparation import TARGET, matrix


class DirectPreparationTests(unittest.TestCase):
    def test_instruction_subclasses_survive_relocation_and_specialization(self):
        @dataclass
        class TaggedInstruction(Instruction):
            tag: str = 'retained'

        program = lower_sme(matrix(), Schedule(matrix_engine='sme'), TARGET)
        sentinel = TaggedInstruction('constant', Value('test_tagged', 'i64'), attrs={'value': 3})
        program = replace(program, body=program.body+[sentinel])
        mapping = {base: base+64 for base, _, _ in program.allocations}
        relocated = _relocate(program, mapping, program.workspace_bytes+64)
        specialized, _ = specialize_direct_preparations(program, (0,))
        for changed in (relocated, specialized):
            copied = changed.body[-1]
            self.assertIsInstance(copied, TaggedInstruction)
            self.assertEqual(copied.tag, 'retained')
            self.assertIsNot(copied, sentinel)
            self.assertIsNot(copied.body, sentinel.body)
        self.assertIsNot(relocated.body[-1].attrs, sentinel.attrs)

    def test_region_pruning_relocation_and_source_emission(self):
        for order in ('source', 'panel', 'panel-split'):
            for output in ('contiguous', 'strided'):
                for rhs in (False, True):
                    program = lower_sme(matrix(epilogue=True), Schedule(matrix_engine='sme',
                        packing_order=order, output_layout=output, pack_rhs=rhs), TARGET)
                    original = repr(program)
                    for index, region in enumerate(program.preparations):
                        if not dict(region.layout).get('conditional'):
                            continue
                        with self.subTest(order=order, output=output, rhs=rhs, index=index):
                            changed, ordinals = specialize_direct_preparations(program, (index,))
                            self.assertNotIn(index, ordinals)
                            self.assertNotIn(region.buffer, {a[0] for a in changed.allocations})
                            self.assertNotIn(region.buffer, {r[1] for r in changed.workspace_references})
                            validate_preparations(changed)
                            mapping, size = _compact_private_allocations(changed.allocations, 0)
                            for base, extent, _ in changed.allocations:
                                if not extent: mapping.setdefault(base, 0)
                            relocated = _relocate(changed, mapping, size)
                            self.assertLess(relocated.workspace_bytes, program.workspace_bytes)
                            for emitter in (ArmCEmitter, ArmLLVMEmitter):
                                source = emitter().emit(relocated)
                                self.assertTrue(source)
                            self.assertEqual(repr(program), original)

    def test_noop_is_identical_and_invalid_indices_rejected(self):
        program = lower_sme(matrix(), Schedule(matrix_engine='sme'), TARGET)
        changed, indices = specialize_direct_preparations(program, ())
        self.assertIs(changed, program)
        self.assertEqual(indices, tuple(range(len(program.preparations))))
        for invalid in ((True,), (-1,), (99,), (0, 0), (1, 0)):
            with self.assertRaises(ValueError):
                specialize_direct_preparations(program, invalid)
        unconditional = lower_sme(matrix('i8'), Schedule(matrix_engine='sme'), TARGET)
        with self.assertRaisesRegex(ValueError, 'conditional'):
            specialize_direct_preparations(unconditional, (0,))

    def test_typed_epilogues_only_remove_conditional_view_allocations(self):
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            for reuse in (False, True):
                program = lower_sme(matrix(dtype, epilogue=True), Schedule(matrix_engine='sme',
                    workspace_reuse=reuse, bf16_mode='sme-standard' if dtype == 'bf16' else 'strict'), TARGET)
                indices = tuple(i for i, r in enumerate(program.preparations) if dict(r.layout).get('conditional'))
                self.assertTrue(indices)
                changed, ordinals = specialize_direct_preparations(program, indices)
                validate_preparations(changed)
                self.assertTrue(all(not dict(r.layout).get('conditional') for r in changed.preparations))
                self.assertEqual(len(ordinals), len(program.preparations)-len(indices))
                mapping, size = _compact_private_allocations(changed.allocations, 0)
                for base, extent, _ in changed.allocations:
                    if not extent: mapping.setdefault(base, 0)
                relocated = _relocate(changed, mapping, size)
                for emitter in (ArmCEmitter, ArmLLVMEmitter):
                    self.assertTrue(emitter().emit(relocated))

    def test_address_escape_and_overlapping_allocations_rejected(self):
        program = lower_sme(matrix(), Schedule(matrix_engine='sme'), TARGET)
        base = program.preparations[0].buffer
        name, _, _, _ = next(ref for ref in program.workspace_references if ref[1] == base)
        address = Value(name, 'i64')
        for instruction in (Instruction('opaque', args=(address,)),
                            Instruction('opaque', attrs={'workspace': base}),
                            Instruction('for', attrs={'iv': Value('invalid_iv', 'i64'), 'extent': address})):
            with self.assertRaisesRegex(ValueError, 'address|workspace'):
                specialize_direct_preparations(replace(program, body=program.body+[instruction]), (0,))
        overlap = replace(program, allocations=program.allocations+((base+1, 8, False),))
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            specialize_direct_preparations(overlap, (0,))


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeDirectPreparationTests(unittest.TestCase):
    def test_direct_stage_matches_ordinary_bits_guards_mutation_and_export(self):
        from aks import CpuTopology, ProgramBundle, export_program
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'direct-preparation'
        root.mkdir(parents=True, exist_ok=False)
        with NativePool(2, cpus=CpuTopology.host().select(2, policy='single-numa'), compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                for side in ('a', 'b'):
                    a, b = input_tensor('a', (17, 19)), input_tensor('b', (19, 23))
                    kernel = Kernel('direct_' + side, a @ b)
                    executable = compiler.build(kernel, schedule=Schedule(matrix_engine='sme'),
                                                backend=backend, target=pool.target)
                    rng = np.random.default_rng(318)
                    arrays = {name: np.array(rng.normal(size=node.shape), dtype='f4',
                              order='F' if side == 'a' else 'C') for name, node in (('a', a), ('b', b))}
                    calls = tuple(executable.prepare(**arrays) for _ in range(2))
                    original = pool.prepare_graph(calls, policy='ready', buffer_checks='native', dispatch='native')
                    plan = original.inspect_preparations()
                    self.assertEqual(plan.saved_preparation_executions, 1)
                    self.assertTrue(plan._layout.direct_regions)
                    guard = np.full((plan.workspace_bytes+7)//8+16, 0xA5A5A5A5A5A5A5A5, 'u8').view('u1')
                    graph = plan.prepare(workspace=guard[64:64+plan.workspace_bytes],
                                         buffer_checks='native', dispatch='native')
                    for step in range(3):
                        arrays['a'] *= .5
                        original()
                        expected = tuple(call.outputs[0].copy() for call in calls)
                        for call in calls:
                            call.outputs[0].fill(np.nan)
                        graph()
                        for call, wanted in zip(calls, expected):
                            np.testing.assert_array_equal(call.outputs[0], wanted)
                        self.assertTrue(np.all(guard[:64] == 0xA5))
                        self.assertTrue(np.all(guard[64+plan.workspace_bytes:] == 0xA5))
                    bindings = dict(arrays, out0=calls[0].outputs[0], out1=calls[1].outputs[0])
                    directory = root/(backend+'-'+side)
                    export_program(graph, directory, bindings=bindings)
                    with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('reload compiled')):
                        with ProgramBundle(directory).prepare(bindings, pool=pool) as restored:
                            arrays['a'] *= .5
                            original()
                            expected = calls[0].outputs[0].copy()
                            for call in calls:
                                call.outputs[0].fill(np.nan)
                            restored()
                            np.testing.assert_array_equal(calls[0].outputs[0], expected)
                    # Mutating layout after preparation must fail before dispatch.
                    # Discard the view afterwards: NumPy can reject restoring a
                    # Fortran owning array's strides after its span was shrunk.
                    array = arrays[side]
                    array.strides = (0, 0)
                    with self.assertRaises(ValueError):
                        graph()

    def test_typed_direct_epilogues_match_ordinary(self):
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.runtime import Compiler
        compiler = Compiler()
        with NativePool(2, cpus=CpuTopology.host().select(2, policy='single-numa'), compiler=compiler) as pool:
            for backend in ('c', 'llvm'):
                for dtype in ('f16', 'bf16', 'i8'):
                    kernel = matrix(dtype, shape=(17, 23, 19), epilogue=True)
                    schedule = Schedule(matrix_engine='sme', bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                    executable = compiler.build(kernel, schedule=schedule, backend=backend, target=pool.target)
                    arrays = {n.attr('name'): np.ones(n.shape, n.dtype.numpy_name) for n in kernel.inputs}
                    arrays['a'] = arrays['a'][:, ::-1]
                    arrays['b'] = arrays['b'][:, ::-1]
                    calls = tuple(executable.prepare(**arrays) for _ in range(2))
                    original = pool.prepare_graph(calls, policy='ready', buffer_checks='native', dispatch='native')
                    plan = original.inspect_preparations()
                    self.assertTrue(plan._layout.direct_regions)
                    guard = np.full((plan.workspace_bytes+7)//8+16, 0xA5A5A5A5A5A5A5A5, 'u8').view('u1')
                    graph = plan.prepare(workspace=guard[64:64+plan.workspace_bytes],
                                         buffer_checks='native', dispatch='native')
                    for step in range(3):
                        arrays['bias'][...] = step - 1
                        original()
                        expected = calls[0].outputs[0].copy()
                        for call in calls:
                            call.outputs[0].fill(np.nan)
                        graph()
                        for call in calls:
                            np.testing.assert_array_equal(call.outputs[0], expected)
                        self.assertTrue(np.all(guard[:64] == 0xA5))
                        self.assertTrue(np.all(guard[64+plan.workspace_bytes:] == 0xA5))


if __name__ == '__main__':
    unittest.main()
