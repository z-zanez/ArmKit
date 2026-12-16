"""Changed-code validation for empty packed reductions, without performance timing."""

from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import OperatorBundle, Schedule, export_bundle
from aks.pool import NativePool
from aks.runtime import Compiler
from test_preparation import matrix


KINDS = ('i8', 'scaled', 'f16', 'bf16')
MODES = ('serial', 'private', 'shared-caller', 'shared-static', 'shared-dynamic')


def configuration(kind, mode):
    schedule = Schedule(matrix_engine='sme', output_layout='strided',
        bf16_mode='sme-standard' if kind == 'bf16' else 'strict', workspace_reuse=True,
        pair_scale_groups=kind == 'scaled', tile_order='column-major')
    if mode != 'serial':
        schedule = replace(schedule, threads=4, task_shape=(16, 16),
                           shared_packing=mode.startswith('shared-'),
                           task_policy=mode.removeprefix('shared-') if mode.startswith('shared-') else 'dynamic')
    return schedule


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native environment')
class ZeroReductionNativeTests(unittest.TestCase):
    def test_packed_empty_reduction_epilogues_policies_and_aot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'zero-reduction'
            root.mkdir(parents=True, exist_ok=True)
            compiler = Compiler()
            records = []
            with NativePool(4, compiler=compiler) as pool:
                for kind in KINDS:
                    for backend in ('c', 'llvm'):
                        for epilogue in (False, True):
                            for mode in MODES:
                                name = f'{kind}-{backend}-{int(epilogue)}-{mode}'
                                with self.subTest(name=name):
                                    graph = matrix('i8' if kind == 'scaled' else kind, shape=(17, 19, 0),
                                        block=(8, 8, 16) if kind == 'scaled' else None, epilogue=epilogue)
                                    schedule = configuration(kind, mode)
                                    executable = compiler.build(graph, schedule=schedule, backend=backend,
                                        target=pool.target, **({'pool': pool} if mode != 'serial' else {}))
                                    profile = compiler.inspect_gemm_execution(graph, schedule=schedule,
                                                target=pool.target, backend=backend)
                                    self.assertEqual(profile['matrix']['logical_operations'], 0)
                                    self.assertEqual(executable.workspace_bytes, profile['workspace_bytes'])
                                    self.check_replays(graph, executable, mode, epilogue, native=True)
                                    bundle_path = export_bundle(executable, root / name)
                                    with patch('aks.runtime.Toolchain.discover', side_effect=AssertionError('AOT compiler discovery')), \
                                         patch('subprocess.run', side_effect=AssertionError('AOT compilation')):
                                        bundle = OperatorBundle(bundle_path)
                                        loaded = bundle.load(**({'pool': pool} if mode != 'serial' else {}))
                                        self.check_replays(graph, loaded, mode, epilogue, native=False)
                                    if schedule.shared_packing:
                                        plan = bundle.manifest['shared_preparation']['plan']
                                        self.assertEqual(bool(plan['preparations']), epilogue)
                                        self.assertTrue(all(p['identity']['layout']['kind'] == 'vector-view'
                                                            for p in plan['preparations']))
                                    records.append(dict(name=name, kind=kind, backend=backend, mode=mode,
                                        epilogue=epilogue, bundle=name, replays=2, aot_replays=2,
                                        fresh_aot_buffers=True, compiler_blocked=True, guards_checked=True,
                                        exact_reference=True, profile=profile))
                                    (root / 'results.json').write_text(json.dumps(dict(cases=records,
                                        performance_comparison=False, release_accepted=False), indent=2)+'\n')
                                    print('ZERO_REDUCTION_CASE_PASS ' + name, flush=True)

    def check_replays(self, graph, executable, mode, epilogue, *, native):
        arrays = {}
        for node in graph.inputs:
            value = np.empty(node.shape, dtype=node.dtype.numpy_name)[..., ::-1]
            if node.attr('name') != 'bias': value.flags.writeable = False
            arrays[node.attr('name')] = value
        node = graph.outputs[0]
        backing = np.full((17, 38), 83, dtype=node.dtype.numpy_name)
        output = backing[:, ::-2]
        raw = np.full(executable.workspace_bytes + 128, 0xA5, np.uint8)
        workspace = raw[64:-64]
        if mode == 'serial':
            call = executable.prepare(**arrays, outputs=(output,), workspace=workspace)
        else:
            options = dict(buffer_checks='native', dispatch='native') if native else {}
            call = executable.prepare_launch(**arrays, outputs=(output,), workspace=workspace, **options)
        for step in range(2):
            if epilogue: arrays['bias'][...] = (np.arange(19, dtype='f4') - step * 11) / 8
            expected = np.broadcast_to(arrays['bias'], (17, 19)) if epilogue else np.zeros((17, 19))
            output.fill(83)
            workspace.fill(0xCD)
            call()
            np.testing.assert_array_equal(output, expected)
            np.testing.assert_array_equal(backing[:, ::2], 83)
            np.testing.assert_array_equal(raw[:64], 0xA5)
            np.testing.assert_array_equal(raw[-64:], 0xA5)


if __name__ == '__main__': unittest.main()
