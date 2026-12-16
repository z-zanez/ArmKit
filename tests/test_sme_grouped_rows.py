"""Row bands follow the live rows of grouped SME traversal."""
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.sme_buffered_rows import can_buffer_rows, row_band_span
from test_auto_schedule import TARGET, offline_compiler
from test_sme_buffered_rows import case, composition
from test_sme_streamed_reduction import schedule


def previous_eligibility(lowerer):
    group = lowerer.schedule.tile_group
    return can_buffer_rows(lowerer) and (not group or group[0] == 1)


def plans(kernel, compiler, target, backend, matrix):
    with patch('aks.sme_buffered_rows.can_buffer_rows', previous_eligibility):
        previous = composition(kernel, compiler, target, backend, matrix=matrix)
    grouped = composition(kernel, compiler, target, backend, matrix=matrix)
    ordinary = composition(kernel, compiler, target, backend, matrix=replace(matrix, tile_group=()))
    return previous, grouped, ordinary


class GroupedRowTests(unittest.TestCase):
    def test_band_lifetimes_follow_actual_group_order(self):
        for m in (1, 17, 33, 65, 97):
            for n in (65, 129, 193, 257):
                for bm in (16, 32):
                    for gm, gn in ((1, 1), (2, 1), (2, 2), (3, 4), (8, 2)):
                        config = replace(schedule('f32'), tile=(bm, 32, 32), tile_group=(gm, gn))
                        lowerer = SimpleNamespace(schedule=config, dot=SimpleNamespace(shape=(m, n)))
                        span = row_band_span(lowerer)
                        self.assertEqual(span, bm if gn*32 >= n else bm*gm)
                        capacity = min(m, span)
                        slots, completed = {}, []
                        mt, nt = (m+bm-1)//bm, (n+31)//32
                        for gmi in range(0, mt, gm):
                            for gni in range(0, nt, gn):
                                for mi in range(gmi, min(mt, gmi+gm)):
                                    for ni in range(gni, min(nt, gni+gn)):
                                        for row in range(mi*bm, min(m, (mi+1)*bm)):
                                            slot = row % span
                                            self.assertLess(slot, capacity)
                                            for column in range(ni*32, min(n, (ni+1)*32)):
                                                slots[slot, column] = row
                                            if ni == nt-1:
                                                self.assertTrue(all(slots.get((slot, c)) == row for c in range(n)))
                                                completed.append(row)
                        self.assertEqual(sorted(completed), list(range(m)))

    def test_grouped_sources_and_composition_capacity(self):
        import llvmlite.binding as llvm
        for dtype in ('f32', 'f16', 'bf16', 'i8'):
            for kind, group in (('softmax', (2, 2)), ('layernorm', (3, 8))):
                kernel, _ = case(dtype, (97, 257, 33), kind, extras=False)
                matrix = schedule(dtype, tile_group=group)
                program = lower_sme(kernel, matrix, TARGET)
                ArmCEmitter().emit(program)
                llvm.parse_assembly(ArmLLVMEmitter().emit(program)).verify()
                before, grouped, ordinary = plans(kernel, offline_compiler(), TARGET, 'c', matrix)
                self.assertGreater(len(before.stages), 1)
                self.assertEqual(len(grouped.stages), 1)
                self.assertLess(grouped.workspace_bytes, before.workspace_bytes)
                if group[1]*matrix.tile[1] >= 257:
                    self.assertEqual(grouped.workspace_bytes, ordinary.workspace_bytes)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'scheduled SME execution required')
class NativeGroupedRowTests(unittest.TestCase):
    def test_grouped_replay_types_tails_parallel_and_export(self):
        from aks import ProgramBundle, export_program
        from aks.group_tuning import _binaries
        from aks.pool import NativePool
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        compiler, records = Compiler(), []
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'grouped-rows'
        root.mkdir(parents=True)
        backends = (os.environ['AKS_GROUPED_ROW_BACKEND'],) if 'AKS_GROUPED_ROW_BACKEND' in os.environ else ('c', 'llvm')
        with NativePool(2, compiler=compiler, placement='single-numa') as pool:
            for backend in backends:
                for dtype in ('f32', 'f16', 'bf16', 'i8'):
                    variants = [((65, 257, 33), 'softmax', (2, 2), {}),
                        ((97, 129, 65), 'layernorm', (3, 4), {}),
                        ((33, 193, 0), 'layernorm', (2, 1), {'k_pipeline':True, 'outline_tiles':True}),
                        ((97, 193, 17), 'softmax', (2, 2), {'threads':2, 'task_rows':32})]
                    for shape, kind, group, options in variants:
                        kernel, values = case(dtype, shape, kind)
                        values = {name: value[..., ::-1] for name, value in values.items()}
                        matrix = schedule(dtype, tile_group=group, **options)
                        if shape[2] == 0:
                            matrix = replace(matrix, tile=(32, 32, 32))
                        plan = composition(kernel, compiler, pool.target, backend, matrix=matrix)
                        self.assertEqual(len(plan.stages), 1)
                        executable = plan.build(compiler, pool=pool)
                        guards = [guarded_empty(node.shape, node.dtype.numpy_name) for node in kernel.outputs]
                        outputs = tuple(g.array[..., ::-1] for g in guards)
                        workspace = guarded_empty((executable.workspace_bytes,), 'u1')
                        call = executable.prepare(**values, outputs=outputs, workspace=workspace.array,
                                                  buffer_checks='native', dispatch='native')
                        def check():
                            with np.errstate(all='ignore'):
                                expected = kernel.interpret(**values)
                            for actual, reference in zip(outputs, expected):
                                if actual.dtype == np.int32:
                                    np.testing.assert_array_equal(actual, reference)
                                else:
                                    np.testing.assert_allclose(actual, reference, rtol=4e-4, atol=4e-4, equal_nan=True)
                            for guard in guards+[workspace]:
                                guard.check()
                        for _ in range(2):
                            values['a'][...] = -values['a']
                            workspace.array.fill(0xA5)
                            call()
                            check()
                        if shape[0] == 65:
                            bindings = dict(values, **{'out'+str(i):v for i,v in enumerate(outputs)})
                            directory = export_program(call.graph, root/(backend+'-'+dtype+'-program'), bindings=bindings)
                            with patch.object(Compiler, '_build_artifact', side_effect=AssertionError('reload compiled')):
                                with ProgramBundle(directory).prepare(bindings, pool=pool) as loaded:
                                    values['bias'][::17] = np.nan
                                    loaded()
                                    check()
                        records.append(dict(backend=backend, dtype=dtype, shape=shape, kind=kind,
                            tile_group=group, options=options, workspace_bytes=executable.workspace_bytes,
                            binaries=_binaries(executable.executable)))
                        (root/'partial.json').write_text(json.dumps(records, indent=2)+'\n')
        (root/'report.json').write_text(json.dumps(dict(status='passed', records=records), indent=2)+'\n')
