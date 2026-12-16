"""Replay existing numerical binaries through the changed ready executor."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import OperatorBundle
from aks.pool import NativePool
from aks.runtime import Compiler, file_hash


@unittest.skipUnless(os.environ.get('AKS_DEPENDENCY_GRAPH_BUNDLES'), 'requires scheduled AOT fixtures')
class ReadyGraphAOTTests(unittest.TestCase):
    def test_ready_managed_branches(self):
        original = Path(os.environ['AKS_DEPENDENCY_GRAPH_BUNDLES'])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS', temporary)) / 'ready-graph'
            root.mkdir(parents=True)
            artifacts, records = [], []
            compiler = Compiler()
            rng = np.random.default_rng(3706)
            with NativePool(2, compiler=compiler) as pool, patch.object(Compiler, 'build', side_effect=AssertionError('numerical compilation')):
                for kind in ('f32', 'i8', 'scaled', 'f16', 'bf16'):
                    for backend in ('c', 'llvm'):
                        for shared in (0, 1):
                            name = f'{kind}-{backend}-{shared}'
                            bundles = []
                            for role in ('left', 'right', 'join'):
                                source = OperatorBundle(original / (name + '-' + role))
                                target = root / (name + '-' + role)
                                target.mkdir()
                                for relative in ('manifest.json', *source.manifest['files']):
                                    destination = target / relative
                                    destination.parent.mkdir(parents=True, exist_ok=True)
                                    shutil.copyfile(source.directory / relative, destination)
                                    self.assertEqual(file_hash(destination), file_hash(source.directory / relative))
                                artifacts.append(dict(name=target.name, manifest_sha256=file_hash(target / 'manifest.json')))
                                bundles.append(OperatorBundle(target))
                            with patch('subprocess.run', side_effect=AssertionError('AOT load compiled')):
                                left_exe, right_exe = (b.load(pool=pool) for b in bundles[:2])
                                join_exe = bundles[2].load()
                            values = {}
                            for node in bundles[0].kernel.inputs:
                                storage = np.empty((*node.shape[:-1], node.shape[-1] * 2), node.dtype.numpy_name)
                                array = storage[..., ::2]
                                array[:] = rng.integers(-2, 3, array.shape) if node.attr('name') in ('a', 'b') else .5
                                values[node.attr('name')] = array
                            other = {key: array.copy() for key, array in values.items()}
                            other['a'] *= -1
                            dtype = 'i4' if kind == 'i8' else 'f4'
                            owners = [np.full((17, 38), -91, dtype) for _ in range(2)]
                            scratch = [np.full(exe.workspace_bytes + 128, 0xC3, 'u1') for exe in (left_exe, right_exe)]
                            left = left_exe.prepare_launch(**values, outputs=(owners[0][:, ::2],), workspace=scratch[0][64:-64])
                            right = right_exe.prepare_launch(**other, outputs=(owners[1][:, ::2],), workspace=scratch[1][64:-64])
                            join = join_exe.prepare(x=left.outputs[0], y=right.outputs[0])
                            for mode in ('ctypes', 'native'):
                                plan = pool.prepare_graph((left, right, join), policy='ready', dispatch=mode, buffer_checks='native')
                                for _ in range(3):
                                    values['a'] *= -1; other['a'] *= -1
                                    plan()
                                    reference = values['a'].astype('f8') @ values['b'].astype('f8')
                                    if kind == 'scaled': reference *= .25
                                    np.testing.assert_array_equal(left.outputs[0], reference)
                                    np.testing.assert_array_equal(right.outputs[0], -reference)
                                    np.testing.assert_array_equal(join.outputs[0], 0)
                                    for owner in owners: np.testing.assert_array_equal(owner[:, 1::2], -91)
                                    for storage in scratch:
                                        np.testing.assert_array_equal(storage[:64], 0xC3)
                                        np.testing.assert_array_equal(storage[-64:], 0xC3)
                                with left._guard._claim(), self.assertRaises(RuntimeError): plan()
                                shape = values['a'].shape
                                values['a'].shape = (*shape, 1)
                                with self.assertRaises(ValueError): plan()
                                values['a'].shape = shape
                                records.append(dict(name=name, mode=mode, replays=3, guards=True,
                                                    plan=plan.dependency_plan.to_dict()))
                            common = np.empty(max(left_exe.workspace_bytes, right_exe.workspace_bytes), 'u1')
                            first = left_exe.prepare_launch(**values, workspace=common)
                            second = right_exe.prepare_launch(**other, workspace=common)
                            tail = join_exe.prepare(x=first.outputs[0], y=second.outputs[0])
                            reused = pool.prepare_graph((first, second, tail), policy='ready')
                            self.assertEqual(reused.dependency_plan.stages, ((0,), (1,), (2,)))
                            reused()
                            np.testing.assert_array_equal(tail.outputs[0], 0)
                            overwrite = right_exe.prepare_launch(**other, outputs=left.outputs)
                            ordered = pool.prepare_graph((left, right, join, overwrite), policy='ready')
                            ordered()
                            np.testing.assert_array_equal(join.outputs[0], 0)
                            np.testing.assert_array_equal(left.outputs[0], -reference)
                            print('READY_GRAPH_CASE_PASS', name, flush=True)
            with self.assertRaises(RuntimeError): plan()
            (root / 'results.json').write_text(json.dumps(dict(cases=records, artifacts=artifacts,
                workspace_reuse_cases=20, overwrite_cases=20, aot_only=True,
                performance_comparison=False, release_accepted=False), indent=2) + '\n')


if __name__ == '__main__': unittest.main()
