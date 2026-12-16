"""Direct input loads must not require a fictitious workspace allocation."""
import os
import unittest
from dataclasses import replace
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor
from aks.lowering import Instruction, LoopProgram, Value
from aks.workspace import plan_workspace


class DirectWorkspaceTests(unittest.TestCase):
    def test_only_proven_direct_inputs_bypass_address_validation(self):
        graph = Kernel('direct_read', input_tensor('x', (19,)))
        address, direct = Value('address', 'i64'), Value('direct', 'bool')
        predicate, offset = Value('predicate', 'bool'), Value('offset', 'i64')
        for op in ('arm_packed_load', 'arm_integer_load', 'arm_half_load'):
            for flag in (True, False, None):
                for tracked in (False, True):
                    attrs = dict(value=64)
                    if tracked:
                        attrs['_workspace_base'] = 64
                    body = [Instruction('constant', address, attrs=attrs)]
                    if flag is not None:
                        body.append(Instruction('constant', direct, attrs=dict(value=flag)))
                    body.append(Instruction(op, Value('result', 'f32'),
                                            (predicate, address, offset, direct), attrs=dict(input=0)))
                    program = LoopProgram(graph, Schedule(workspace_reuse=True), body, 0, workspace_bytes=128)
                    buffers = {64: dict(size=64, pinned=False)} if tracked else {}
                    if flag is not True and not tracked:
                        with self.assertRaisesRegex(ValueError, 'untracked workspace address'):
                            plan_workspace(program, buffers)
                    else:
                        result = plan_workspace(program, buffers)
                        self.assertEqual(result.workspace_bytes, 0 if flag is True else 64)

    def test_normal_affine_paths_remain_scratch_free_with_reuse(self):
        from aks.arm import lower_sve
        from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
        for dtype in ('f32', 'f16', 'bf16', 'i8', 'u8', 'i32'):
            x = input_tensor('x', (3, 1031), dtype)
            shared = (x.cast('f32') * .125).exp()
            graph = Kernel('direct_many_outputs', tuple(shared + i for i in range(19)))
            target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
            schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1))
            original = lower_sve(graph, schedule, target)
            candidate = lower_sve(graph, replace(schedule, workspace_reuse=True), target)
            self.assertEqual((original.workspace_bytes, candidate.workspace_bytes), (0, 0))
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                self.assertEqual(emitter().emit(original), emitter().emit(candidate))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm worker')
class NativeDirectWorkspaceTests(unittest.TestCase):
    def test_input_types_layouts_replay_and_guarded_outputs(self):
        from pathlib import Path
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS']) / 'direct-workspace')
        for dtype, storage in (('f32','f4'), ('f16','f2'), ('i8','i1'), ('u8','u1'), ('i32','i4')):
            x = input_tensor('x', (3, 19), dtype)
            shared = (x.cast('f32') * .125).exp()
            graph = Kernel('direct_workspace', (shared, shared + 1, shared > 2))
            owner = guarded_copy(np.arange(3 * 39, dtype=storage).reshape(3,39) % 8)
            arrays = dict(x=owner.array[:,1::2][:,::-1])
            for backend in ('c','llvm'):
                schedule = Schedule(matrix_engine='sve', tile=(1,Target.host().sve_bits//32,1),
                                    workspace_reuse=True, output_layout='strided')
                exe = compiler.build(graph, backend=backend, schedule=schedule)
                self.assertEqual(exe.workspace_bytes, 0)
                outputs = [guarded_empty((3,39), 'bool' if i == 2 else 'f4') for i in range(3)]
                call = exe.prepare(**arrays, outputs=[v.array[:,1::2][:,::-1] for v in outputs])
                for _ in range(2):
                    for actual, expected in zip(call(),graph.interpret(**arrays)):
                        np.testing.assert_allclose(actual,expected,rtol=4e-5,atol=4e-6)
                    owner.check()
                    for value in outputs: value.check()
