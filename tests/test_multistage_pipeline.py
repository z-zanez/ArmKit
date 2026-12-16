"""Bounded register-carried pipelines, not asynchronous memory-copy stages."""

from dataclasses import replace
from itertools import count
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aks import Schedule
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.preparation import validate_preparations
from aks.sme_outline import stream_regions
from test_packed_traversal import target as packed_target
from test_preparation import matrix
from test_scan import instructions


def target(bits=512):
    result = packed_target(bits)
    return replace(result, features=(*result.features, 'sme-f32f32'))


class MultistagePipelineTests(unittest.TestCase):
    def test_roundtrip_and_short_extent_clamp(self):
        for ahead in (1, 2, 3):
            config = Schedule(matrix_engine='sme', k_pipeline=True, reduction_unroll=4,
                              load_ahead=ahead, threads=2)
            self.assertEqual(Schedule(**config.to_dict()), config)
            self.assertEqual(config.child_schedule().load_ahead, ahead)
            for groups in range(9):
                program = lower_sme(matrix('f32', (3, 5, groups)),
                    replace(config, threads=1), target())
                loops = [i for i in instructions(program.body) if i.op == 'reduce_group']
                self.assertEqual(bool(loops), groups >= max(1, ahead) + 4)
                for loop in loops:
                    self.assertEqual(len(loop.attrs['accs']), max(1, ahead) * 3)
                    self.assertFalse(set(loop.args) & set(loop.attrs['accs']))

    def test_both_emitters_types_layouts_scale_boundaries_and_workspace(self):
        for bits in (128, 512, 2048):
            lanes = bits // 32
            for dtype in ('f32', 'f16', 'bf16', 'i8'):
                for paired in ((False, True) if dtype == 'i8' else (False,)):
                    block = (7, 11, 17) if dtype == 'i8' else None
                    kernel = matrix(dtype, (lanes + 1, 2 * lanes + 3, 39),
                                    block=block, epilogue=True)
                    base = Schedule(matrix_engine='sme', tile=(lanes, 2 * lanes, 32),
                        k_pipeline=True, reduction_unroll=4, pair_scale_groups=paired,
                        bf16_mode='sme-standard' if dtype == 'bf16' else 'strict',
                        output_layout='strided')
                    original = lower_sme(kernel, base, target(bits))
                    for ahead, options in ((2, {}), (3, {}), (2, {'outline_tiles': True}),
                            (2, {'panel_columns': 2 * lanes}) if dtype != 'f32'
                            else (2, {'pack_rhs': True, 'za_pack': True})):
                        program = lower_sme(kernel, replace(base, load_ahead=ahead, **options), target(bits))
                        if not options:
                            self.assertEqual(program.workspace_bytes, original.workspace_bytes)
                        validate_preparations(program)
                        stream_regions(program)
                        for emitter in (ArmCEmitter, ArmLLVMEmitter):
                            source = emitter().emit(program)
                            self.assertTrue(source)
                            if emitter is ArmLLVMEmitter:
                                from llvmlite import binding
                                binding.parse_assembly(source).verify()

    def test_each_scale_slot_uses_its_own_extent(self):
        from aks.sme_k_pipeline import pipeline
        for block in (1, 3, 7, 17, 32):
            kernel = matrix('i8', (17, 19, 97), block=(7, 11, block))
            config = Schedule(matrix_engine='sme', tile=(16, 32, 32), pair_scale_groups=True,
                              k_pipeline=True, reduction_unroll=4, load_ahead=2)
            with patch('aks.sme_k_pipeline.pipeline', wraps=pipeline) as transformed:
                lower_sme(kernel, config, target())
            self.assertTrue(transformed.call_args_list)
            self.assertTrue(all(c.kwargs['groups'] == (block + 3) // 4
                                for c in transformed.call_args_list))

    @unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'native AArch64 inline-assembly parser required')
    def test_aarch64_assembly_for_multistage_phi_values(self):
        from llvmlite import binding
        binding.initialize_all_targets()
        binding.initialize_all_asmprinters()
        binding.initialize_native_asmparser()
        machine = binding.Target.from_triple('aarch64-linux-gnu').create_target_machine(
            features='+sme,+sve2,+bf16,+fullfp16')
        for dtype in ('f32', 'f16', 'bf16', 'i8'):
            for block in ((None, (7, 11, 17)) if dtype == 'i8' else (None,)):
                kernel = matrix(dtype, (17, 35, 39), block=block, epilogue=True)
                schedule = Schedule(matrix_engine='sme', tile=(16, 32, 32), k_pipeline=True,
                    reduction_unroll=4, load_ahead=2, pair_scale_groups=block is not None,
                    bf16_mode='sme-standard' if dtype == 'bf16' else 'strict')
                module = binding.parse_assembly(ArmLLVMEmitter().emit(lower_sme(kernel, schedule, target())))
                module.verify()
                module.triple, module.data_layout = 'aarch64-linux-gnu', str(machine.target_data)
                self.assertIn('mopa', machine.emit_assembly(module))

    def test_discovery_short_scale_and_operand_budget(self):
        from aks.auto_schedule import _pipeline_aheads
        from aks.tuning import TuningConfig
        for k, block, expected in ((20, 32, (0,)), (21, 32, (0, 2)), (97, 17, (0,))):
            kernel = matrix('i8', (17, 19, k), block=(7, 11, block))
            products = [n for n in kernel.nodes if n.op == 'block_scaled_matmul']
            config = TuningConfig(Schedule(matrix_engine='sme', tile=(16, 64, 32)))
            self.assertEqual(_pipeline_aheads(config, products, target(), first_geometry=True), expected)
            self.assertEqual(_pipeline_aheads(config, products, target(), first_geometry=False), (0,))
        large = replace(config, schedule=replace(config.schedule, tile=(32, 64, 32)))
        kernel = matrix('f32', (41, 79, 53))
        products = [n for n in kernel.nodes if n.op == 'matmul']
        self.assertEqual(_pipeline_aheads(large, products, target(), first_geometry=True), (0,))

    def test_deeper_pipeline_rejects_compute_defined_values(self):
        from aks.lowering import Instruction, Value
        from aks.sme_k_pipeline import pipeline
        names = count()
        def value(dtype):
            return Value('v' + str(next(names)), dtype)
        def constant(body, number):
            result = value('i64')
            body.append(Instruction('constant', result=result, attrs={'value': number}))
            return result
        def load(body, group):
            result = value('vi8')
            body.append(Instruction('load', result=result, args=(group,)))
            return [result], [result]
        lowerer = SimpleNamespace(groups=2, value=value, const=constant,
            schedule=Schedule(matrix_engine='sme', k_pipeline=True, load_ahead=2, reduction_unroll=4))
        with self.assertRaisesRegex(ValueError, 'must not define'):
            pipeline(lowerer, [], load, lambda body, operands: constant(body, 17), 'vi8', 1, 1)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME')
class NativeMultistagePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_fp32_pipeline import NativeFP32PipelineTests
        NativeFP32PipelineTests.setUpClass.__func__(cls)
        cls.root = cls.root / 'multistage'
        cls.root.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_fp32_replay_strides_guards_and_order(self):
        from test_fp32_pipeline import NativeFP32PipelineTests
        build = self.compiler.build
        for ahead in (1, 2):
            def multistage(*args, **kwargs):
                schedule = kwargs['schedule']
                if schedule.k_pipeline:
                    kwargs['schedule'] = replace(schedule, reduction_unroll=4, load_ahead=ahead)
                return build(*args, **kwargs)
            with patch.object(self.compiler, 'build', side_effect=multistage):
                NativeFP32PipelineTests.test_order_guards_mutation_and_row_epilogues(self)

    def test_packed_types_panels_and_deployment(self):
        from test_sme_row_panel import NativeRowPanelTests
        build = self.compiler.build
        def multistage(*args, **kwargs):
            kwargs['schedule'] = replace(kwargs['schedule'], k_pipeline=True,
                                         reduction_unroll=4, load_ahead=2)
            return build(*args, **kwargs)
        with patch.object(self.compiler, 'build', side_effect=multistage):
            NativeRowPanelTests.test_types_tails_strides_and_row_epilogue(self)
            NativeRowPanelTests.test_shared_preparation_and_aot_with_direct_rhs(self)

    def test_scaled_order_guards_and_deployment(self):
        from aks.runtime import Compiler
        from test_scaled_pipeline import NativeScaledPipelineTests
        build = Compiler.build
        for ahead in (1, 2):
            def multistage(compiler, *args, **kwargs):
                schedule = kwargs.get('schedule')
                if schedule is not None and schedule.k_pipeline:
                    kwargs['schedule'] = replace(schedule, reduction_unroll=4, load_ahead=ahead)
                return build(compiler, *args, **kwargs)
            with patch.object(Compiler, 'build', multistage):
                NativeScaledPipelineTests.test_order_mutation_guards_and_scale_tails(self)
                NativeScaledPipelineTests.test_shared_preparation_and_compiler_free_deployment(self)


if __name__ == '__main__':
    unittest.main()
