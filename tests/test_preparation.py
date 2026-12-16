import copy
from dataclasses import replace
import json
import unittest

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.lowering import Instruction, Value
from aks.partition import partition
from aks.preparation import plan_preparations, validate_preparations
from aks.preparation_lowering import lower_preparation_stages, emit_preparation_stage, _relocate


TARGET = Target('aarch64-linux-gnu', features=('sme', 'sve', 'sve2', 'sme-f32f32',
    'sme-i8i32', 'sme-f16f32', 'sme-b16f32'), sve_bits=512, sme_bits=512)


def matrix(dtype='f32', shape=(33, 65, 19), block=None, epilogue=False):
    m, n, k = shape
    a, b = input_tensor('a', (m, k), dtype), input_tensor('b', (k, n), dtype)
    if block is None:
        result = a @ b
    else:
        from aks import block_scaled_matmul
        bm, bn, bk = block
        sa = input_tensor('sa', ((m + bm - 1)//bm, (k + bk - 1)//bk))
        sb = input_tensor('sb', ((k + bk - 1)//bk, (n + bn - 1)//bn))
        result = block_scaled_matmul(a, b, sa, sb, block=block)
    if epilogue:
        result = result.cast('f32') + input_tensor('bias', (n,))
    return Kernel('prepare_matrix', result)


class PreparationTests(unittest.TestCase):
    def lower(self, kernel, **kwargs):
        options = dict(matrix_engine='sme')
        options.update(kwargs)
        return lower_sme(kernel, Schedule(**options), TARGET)

    def plan(self, kernel, **kwargs):
        options = dict(matrix_engine='sme', threads=4, task_rows=16)
        options.update(kwargs)
        schedule = Schedule(**options)
        tasks = partition(kernel, schedule)
        programs = tuple(lower_sme(task.kernel, schedule.child_schedule(), TARGET) for task in tasks.tasks)
        return plan_preparations(tasks, programs).to_dict(), tasks, programs

    def test_regions_cover_every_dtype_and_physical_layout(self):
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            for workspace_reuse in (False, True):
                for epilogue in (False, True):
                    with self.subTest(dtype=dtype, reuse=workspace_reuse, epilogue=epilogue):
                        kwargs = dict(workspace_reuse=workspace_reuse)
                        if dtype == 'bf16': kwargs['bf16_mode'] = 'sme-standard'
                        program = self.lower(matrix(dtype, epilogue=epilogue), **kwargs)
                        validate_preparations(program)
                        self.assertGreaterEqual(len(program.preparations), 2)
                        for region in program.preparations:
                            self.assertLessEqual(region.buffer + region.size, program.workspace_bytes)
                            json.dumps(region.to_dict())
                        # Annotations are not part of either emitted source.
                        stripped = replace(program, preparations=(), allocations=())
                        for emitter in (ArmCEmitter, ArmLLVMEmitter):
                            self.assertEqual(emitter().emit(program), emitter().emit(stripped))

    def test_fp32_all_packing_orders_and_output_layouts(self):
        for order in ('source', 'panel', 'panel-split'):
            for rhs in (False, True):
                for output in ('contiguous', 'strided'):
                    program = self.lower(matrix(), packing_order=order, pack_rhs=rhs, output_layout=output)
                    validate_preparations(program)
                    a, b = program.preparations
                    self.assertTrue(dict(a.layout)['conditional'])
                    self.assertEqual(dict(b.layout)['conditional'], not rhs)
                    self.assertEqual(dict(b.layout)['panel'], 32 if rhs else 0)

    def test_shared_input_is_selected_by_partition_axis(self):
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            for axis in (0, 1):
                options = dict(task_axis=axis)
                if dtype == 'bf16': options['bf16_mode'] = 'sme-standard'
                plan, tasks, _ = self.plan(matrix(dtype), **options)
                shared = [g for g in plan['preparations'] if g['shared']]
                self.assertEqual(len(shared), 1)
                group = shared[0]
                binding = group['identity']['source']['bindings'][0]
                self.assertEqual(binding['view']['nodes'][0]['attrs']['name'], 'b' if axis == 0 else 'a')
                self.assertEqual(len(group['consumers']), len(tasks.tasks))
                self.assertGreater(plan['deduplicated_storage_bytes'], 0)
                self.assertLess(plan['workspace_bytes'], plan['original_workspace_bytes'])
                self.assertFalse(plan['execution_enabled'])
                self.assertEqual(plan['lifetime'], 'one-launch')

    def test_block_scales_share_only_matching_domains(self):
        kernel = matrix('i8', block=(16, 16, 7), epilogue=True)
        for axis in (0, 1):
            plan, tasks, programs = self.plan(kernel, task_axis=axis)
            for program in programs:
                validate_preparations(program)
                kinds = [dict(region.layout)['kind'] for region in program.preparations]
                self.assertEqual(kinds[:4], ['sme-words', 'sme-words', 'scale-expansion', 'scale-expansion'])
            kinds = {g['identity']['layout']['kind'] for g in plan['preparations'] if g['shared']}
            self.assertTrue({'sme-words', 'scale-expansion'} <= kinds)
            self.assertTrue(plan['private_allocations'])
            for item in plan['private_allocations']:
                self.assertLessEqual(item['offset'] + item['size'], plan['workspace_bytes'])

    def test_equal_sizes_do_not_merge_distinct_inputs(self):
        plan, _, _ = self.plan(matrix('i8', shape=(32, 32, 32)), task_rows=32)
        self.assertEqual(len(plan['preparations']), 2)
        self.assertFalse(any(g['shared'] for g in plan['preparations']))
        self.assertNotEqual(plan['preparations'][0]['id'], plan['preparations'][1]['id'])

    def test_transposed_and_sliced_source_views_are_retained(self):
        a = input_tensor('a', (19, 70)).T[1:67:2]
        b = input_tensor('b', (19, 130))[:, ::2]
        plan, _, _ = self.plan(Kernel('views', a @ b), task_axis=1)
        shared = [g for g in plan['preparations'] if g['shared']]
        self.assertEqual(len(shared), 1)
        source_ops = [n['op'] for n in shared[0]['identity']['source']['bindings'][0]['view']['nodes']]
        self.assertIn('transpose', source_ops)
        self.assertIn('index', source_ops)

    def test_zero_extents_and_zero_reduction(self):
        for dtype in ('f32', 'i8'):
            for shape in ((0, 9, 7), (7, 0, 9), (7, 9, 0)):
                plan, _, programs = self.plan(matrix(dtype, shape=shape))
                for program in programs: validate_preparations(program)
                self.assertGreaterEqual(plan['workspace_bytes'], 0)
                if not shape[0] or not shape[1]:
                    self.assertFalse(plan['preparations'])

    def test_zero_reduction_never_borrows_output_or_epilogue_allocation(self):
        for kind in ('i8', 'scaled', 'f16', 'bf16'):
            for epilogue in (False, True):
                for reuse in (False, True):
                    dtype = 'i8' if kind == 'scaled' else kind
                    kernel = matrix(dtype, shape=(33, 35, 0),
                                    block=(8, 8, 16) if kind == 'scaled' else None, epilogue=epilogue)
                    options = dict(workspace_reuse=reuse, task_shape=(16, 16), task_rows=0,
                                   bf16_mode='sme-standard' if kind == 'bf16' else 'strict')
                    with self.subTest(kind=kind, epilogue=epilogue, reuse=reuse):
                        plan, tasks, programs = self.plan(kernel, **options)
                        self.assertEqual(bool(plan['preparations']), epilogue)
                        self.assertTrue(all(g['identity']['layout']['kind'] == 'vector-view'
                                            for g in plan['preparations']))
                        for program in programs:
                            self.assertEqual(bool(program.setup), epilogue)
                            validate_preparations(program)
                        stages = lower_preparation_stages(tasks, programs)
                        self.assertEqual(bool(stages.producers), epilogue)
                        if kind == 'scaled':
                            self.assertGreater(plan['workspace_bytes'], 0)
                            self.assertEqual(len(plan['private_allocations']), len(tasks.tasks))
                        for stage in stages.consumers:
                            for backend in ('c', 'llvm'):
                                emit_preparation_stage(stage, backend)

    def test_rejects_incomplete_or_overlapping_regions(self):
        program = self.lower(matrix('i8'))
        with self.assertRaisesRegex(ValueError, 'undeclared'):
            validate_preparations(replace(program, preparations=program.preparations[:1]))
        region = program.preparations[0]
        for invalid in (replace(region, stop=len(program.setup)+1),
                        replace(region, buffer=program.workspace_bytes),
                        replace(region, size=region.size+1)):
            with self.assertRaises(ValueError):
                validate_preparations(replace(program, preparations=(invalid, *program.preparations[1:])))
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            validate_preparations(replace(program, preparations=(region, region)))

    def test_rejects_dependencies_between_preparation_regions(self):
        program = copy.deepcopy(self.lower(matrix('i8')))
        region = program.preparations[1]
        program.setup[region.start].args = (Value('external_setup_value', 'i64'),)
        with self.assertRaisesRegex(ValueError, 'depends'):
            validate_preparations(program)

    def test_rejects_compute_capture_and_task_mismatch(self):
        program = self.lower(matrix())
        captured = next(ins.result for ins in program.setup if ins.result is not None)
        mutated = replace(program, body=program.body + [Instruction('add', Value('capture', 'i64'), (captured, captured))])
        with self.assertRaisesRegex(ValueError, 'captures'):
            validate_preparations(mutated)
        _, tasks, programs = self.plan(matrix())
        with self.assertRaisesRegex(ValueError, 'one lowered'):
            plan_preparations(tasks, programs[:1])
        with self.assertRaisesRegex(ValueError, 'does not match'):
            plan_preparations(tasks, (program, *programs[1:]))

    def test_plan_is_deterministic_and_returns_detached_data(self):
        kernel = matrix('i8')
        first, tasks, programs = self.plan(kernel)
        second = plan_preparations(tasks, programs)
        self.assertEqual(first, second.to_dict())
        detached = second.to_dict()
        detached['preparations'].clear()
        self.assertEqual(first, second.to_dict())

    def test_shared_program_validation_preserves_task_bindings(self):
        from unittest.mock import patch
        from aks.shared_launch import lower_tasks

        kernel = matrix('bf16', shape=(64, 128, 31))
        schedule = Schedule(matrix_engine='sme', threads=4, task_shape=(16, 32),
                            bf16_mode='sme-standard', shared_packing=True)
        tasks = partition(kernel, schedule)
        programs = lower_tasks(tasks, schedule, TARGET)
        self.assertLess(len({id(p) for p in programs}), len(programs))
        expected = plan_preparations(tasks, tuple(copy.deepcopy(p) for p in programs))
        with patch('aks.preparation.validate_preparations', wraps=validate_preparations) as check:
            actual = plan_preparations(tasks, programs)
            self.assertEqual(check.call_count, len({id(p) for p in programs}))
        self.assertEqual(actual.to_dict(), expected.to_dict())

    def test_validation_reuse_does_not_hide_distinct_or_later_invalid_program(self):
        from aks.shared_launch import lower_tasks

        kernel = matrix('i8', shape=(64, 64, 19))
        schedule = Schedule(matrix_engine='sme', threads=4, task_rows=16)
        tasks = partition(kernel, schedule)
        programs = lower_tasks(tasks, schedule, TARGET)
        plan_preparations(tasks, programs)
        bad = replace(programs[-1], preparations=programs[-1].preparations[:1])
        with self.assertRaisesRegex(ValueError, 'undeclared'):
            plan_preparations(tasks, (*programs[:-1], bad))
        program = programs[0]
        program.setup.append(Instruction('constant', Value('unexpected_setup', 'i64'), attrs={'value': 0}))
        with self.assertRaisesRegex(ValueError, 'undeclared'):
            plan_preparations(tasks, programs)

    def test_rejects_wrong_input_or_write_allocation(self):
        original = self.lower(matrix('i8'))
        region = original.preparations[0]
        wrong = replace(region, operand=original.preparations[1].operand)
        with self.assertRaisesRegex(ValueError, 'undeclared input'):
            validate_preparations(replace(original, preparations=(wrong, *original.preparations[1:])))
        references = tuple((name, original.workspace_bytes if base == region.buffer else base, unit, addend)
                           for name, base, unit, addend in original.workspace_references)
        with self.assertRaisesRegex(ValueError, 'outside'):
            validate_preparations(replace(original, workspace_references=references))

    def test_compiler_inspection_does_not_compile(self):
        from unittest.mock import patch
        from aks.runtime import Compiler
        compiler = Compiler.__new__(Compiler)
        with patch('subprocess.run', side_effect=AssertionError('analysis compiled code')):
            plan = compiler.inspect_preparation(matrix('i8'), target=TARGET,
                schedule=Schedule(matrix_engine='sme', threads=4, task_rows=16))
        self.assertEqual(plan.to_dict(), self.plan(matrix('i8'))[0])
        with self.assertRaises(ValueError):
            compiler.inspect_preparation(matrix(), target=TARGET, schedule=Schedule(threads=4))

    def test_scaled_private_scratch_is_not_shared(self):
        plan, _, _ = self.plan(matrix('i8', block=(16, 16, 7)), task_axis=1)
        intervals = [(g['offset'], g['offset'] + g['size']) for g in plan['preparations']]
        intervals += [(p['offset'], p['offset'] + p['size']) for p in plan['private_allocations']]
        ordered = sorted(intervals)
        self.assertTrue(all(left[1] <= right[0] for left, right in zip(ordered, ordered[1:])))
        self.assertEqual(len(plan['private_allocations']), len(plan['partition']['tasks']))

    def test_int8_workspace_matches_independent_padded_word_formula(self):
        m, n, k = 33, 65, 19
        groups = (k + 3) // 4
        packed = lambda extent: ((extent + 15) // 16) * groups * 16 * 4
        for axis in (0, 1):
            extent = (m, n)[axis]
            pieces = [min(16, extent - start) for start in range(0, extent, 16)]
            common = packed((m, n)[1-axis])
            original = sum(packed(piece) + common for piece in pieces)
            shared = sum(packed(piece) for piece in pieces) + common
            plan, _, _ = self.plan(matrix('i8', shape=(m, n, k)), task_axis=axis)
            self.assertEqual(plan['original_workspace_bytes'], original)
            self.assertEqual(plan['workspace_bytes'], shared)
            self.assertEqual(plan['deduplicated_storage_bytes'], original - shared)

    def test_rejects_compute_write_to_prepared_storage(self):
        program = self.lower(matrix('i8'))
        name, base, unit, addend = next(ref for ref in program.workspace_references
            if ref[1] == program.preparations[0].buffer)
        write = Instruction('workspace_store', args=(Value(name, 'i64'), Value('dummy', 'f32')))
        with self.assertRaisesRegex(ValueError, 'captures|writes shared'):
            validate_preparations(replace(program, body=program.body + [write]))

    def test_stages_emit_both_backends_without_changing_originals(self):
        for dtype in ('f32', 'i8', 'f16', 'bf16'):
            for axis in (0, 1):
                for reuse in (False, True):
                    with self.subTest(dtype=dtype, axis=axis, reuse=reuse):
                        options = dict(task_axis=axis, workspace_reuse=reuse)
                        if dtype == 'bf16': options['bf16_mode'] = 'sme-standard'
                        plan, tasks, programs = self.plan(matrix(dtype, epilogue=True), **options)
                        original = [(ArmCEmitter().emit(p), ArmLLVMEmitter().emit(p)) for p in programs]
                        stages = lower_preparation_stages(tasks, programs)
                        self.assertEqual(len(stages.producers), len(plan['preparations']))
                        self.assertEqual(len(stages.consumers), len(tasks.tasks))
                        for stage in stages.producers + stages.consumers:
                            self.assertFalse(stage.program.setup)
                            self.assertEqual(stage.program.workspace_bytes, plan['workspace_bytes'])
                            for backend in ('c', 'llvm'):
                                source = emit_preparation_stage(stage, backend)
                                self.assertIn('aks_kernel', source)
                                if stage.role == 'prepare':
                                    self.assertNotIn('aks_sme_body', source)
                                    self.assertNotIn('svmopa_', source)
                        self.assertEqual(original, [(ArmCEmitter().emit(p), ArmLLVMEmitter().emit(p)) for p in programs])

    def test_producers_and_consumers_use_same_relocated_addresses(self):
        for axis in (0, 1):
            plan, tasks, programs = self.plan(matrix('i8', block=(16, 16, 7)), task_axis=axis)
            stages = lower_preparation_stages(tasks, programs)
            for group, producer in zip(plan['preparations'], stages.producers):
                self.assertTrue(producer.program.workspace_references)
                self.assertEqual({ref[1] for ref in producer.program.workspace_references}, {group['offset']})
                for consumer in group['consumers']:
                    task, old_base = consumer['task'], consumer['buffer']
                    refs = {name for name, base, _, _ in programs[task].workspace_references if base == old_base}
                    actual = [base for name, base, _, _ in stages.consumers[task].program.workspace_references if name in refs]
                    self.assertTrue(actual)
                    self.assertEqual(set(actual), {group['offset']})

    def test_stage_split_retains_guards_and_body_instruction_order(self):
        _, tasks, programs = self.plan(matrix(), pack_rhs=True, packing_order='panel-split')
        stages = lower_preparation_stages(tasks, programs)

        def structure(block):
            return [(i.op, i.result, i.args, structure(i.body)) for i in block]

        for producer in stages.producers:
            original = programs[producer.task]
            region = original.preparations[producer.region]
            self.assertEqual(structure(producer.program.body), structure(original.setup[region.start:region.stop]))
        for consumer, original in zip(stages.consumers, programs):
            self.assertEqual(structure(consumer.program.body), structure(original.body))

    def test_stages_with_empty_and_zero_reduction_shapes(self):
        for dtype in ('f32', 'i8', 'f16'):
            for shape in ((0, 9, 7), (7, 0, 9), (7, 9, 0)):
                _, tasks, programs = self.plan(matrix(dtype, shape=shape))
                stages = lower_preparation_stages(tasks, programs)
                for stage in stages.producers + stages.consumers:
                    for backend in ('c', 'llvm'):
                        emit_preparation_stage(stage, backend)

    def test_relocation_preserves_units_addends_and_direct_addresses(self):
        program = self.lower(matrix('i8'))
        mapping = {base: base + 256 for base, _, _ in program.allocations}
        probe = Instruction('arm_gather', attrs={'workspace': program.allocations[0][0]})
        program = replace(program, body=program.body + [probe])
        moved = _relocate(program, mapping, program.workspace_bytes + 256)
        self.assertEqual(moved.body[-1].attrs['workspace'], probe.attrs['workspace'] + 256)
        old = {name: (base, unit, addend) for name, base, unit, addend in program.workspace_references}
        for name, base, unit, addend in moved.workspace_references:
            self.assertEqual((base, unit, addend), (old[name][0] + 256, old[name][1], old[name][2]))
        self.assertIsNone(moved.workspace_plan)

    def test_relocation_rejects_stale_or_incomplete_address_records(self):
        program = self.lower(matrix('i8'))
        refs = program.workspace_references
        mapping = {base: base for base, _, _ in program.allocations}
        for bad in (refs + refs[:1], refs + (('missing', 0, 1, 0),),
                    ((refs[0][0], refs[0][1], 0, 0),) + refs[1:],
                    ((refs[0][0], refs[0][1], refs[0][2], 99999),) + refs[1:]):
            with self.assertRaises(ValueError):
                _relocate(replace(program, workspace_references=bad), mapping, program.workspace_bytes)
        with self.assertRaises(ValueError):
            _relocate(program, {}, program.workspace_bytes)

    def test_private_partial_aliases_keep_relative_offsets(self):
        _, tasks, programs = self.plan(matrix('i8'))
        modified = []
        for p in programs:
            base = (p.workspace_bytes + 63) // 64 * 64
            allocations = p.allocations + ((base, 128, False), (base, 64, False), (base+64, 128, False))
            modified.append(replace(p, allocations=allocations, workspace_bytes=base+192))
        stages = lower_preparation_stages(tasks, modified)
        plan = stages.plan.to_dict()
        for task in range(len(tasks.tasks)):
            items = [p for p in plan['private_allocations'] if p['task'] == task]
            self.assertEqual(len({p['offset'] - p['buffer'] for p in items}), 1)
        ranges = [(min(p['offset'] for p in plan['private_allocations'] if p['task'] == task),
                   max(p['offset']+p['size'] for p in plan['private_allocations'] if p['task'] == task))
                  for task in range(len(tasks.tasks))]
        self.assertTrue(all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])))

    def test_vector_half_packing_is_validated_as_workspace_write(self):
        from aks.workspace import ADDRESS_ARGUMENT
        self.assertIn('pack_store8halfs', ADDRESS_ARGUMENT)
        p = self.lower(matrix('f16', shape=(32, 64, 32)), workspace_reuse=True)
        validate_preparations(p)
        def ops(block):
            return [op for i in block for op in [i.op, *ops(i.body)]]
        self.assertIn('pack_store8halfs', ops(p.setup))

    def test_sve_no_preparation_stages_still_relocate_private_scratch(self):
        from aks.arm import lower_sve
        a = input_tensor('a', (33, 65))
        first = a.cumsum(1)
        graph = Kernel('scan_chain', (first * .5).cumsum(1))
        schedule = Schedule(matrix_engine='sve', tile=(1, 16, 1), threads=4, task_rows=16, workspace_reuse=True)
        tasks = partition(graph, schedule)
        programs = tuple(lower_sve(task.kernel, schedule.child_schedule(), TARGET) for task in tasks.tasks)
        stages = lower_preparation_stages(tasks, programs)
        self.assertFalse(stages.producers)
        for stage in stages.consumers:
            for backend in ('c', 'llvm'):
                emit_preparation_stage(stage, backend)


if __name__ == '__main__':
    unittest.main()
