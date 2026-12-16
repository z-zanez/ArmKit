"""Real staged DAG reloads; compilation forbidden after export, no retiming."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from aks import CpuTopology, ProgramBundle, export_program
from aks.pool import NativePool
from aks.runtime import Compiler, file_hash
from test_graph_preparation_native import matrices


def bindings_for(graph, values):
    bindings = {f'{name}{i}': value for i, row in enumerate(values) for name, value in row.items()}
    bindings.update((f'out{i}', call.outputs[0]) for i, call in enumerate(graph.original_calls))
    return bindings


def clone_bindings(bindings):
    seen, result = {}, {}
    for name, value in bindings.items():
        if id(value) not in seen:
            copy = np.empty(value.shape, value.dtype)
            if value.ndim and value.strides[-1] < 0:
                copy = copy[..., ::-1]
            copy[...] = value
            seen[id(value)] = copy
        result[name] = seen[id(value)]
    return result


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeProgramPreparationBundleTests(unittest.TestCase):
    def test_relocated_reloads_and_changed_inputs(self):
        compiler, records = Compiler(), []
        root = Path(os.environ['AKS_TEST_ARTIFACTS'])/'program-preparation-bundle'
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as temporary, \
                NativePool(2, cpus=CpuTopology.host().select(2), compiler=compiler) as pool:
            for backend in ('llvm', 'c'):
                for dtype in ('f32', 'f16', 'bf16', 'i8', 'block'):
                    original, kernels, values, _ = matrices(compiler, pool, dtype, backend, 'both', guarded=False)
                    graph = original.inspect_preparations().prepare(buffer_checks='native', dispatch='native')
                    directory = Path(temporary)/(backend+'-'+dtype)
                    public = bindings_for(original, values)
                    export_program(graph, directory, bindings=public)
                    moved = directory.with_name(directory.name+'-moved')
                    directory.rename(moved)
                    fresh = clone_bindings(public)
                    with patch('subprocess.run', side_effect=AssertionError('reload compiled')), \
                            patch.object(Compiler, '_build_artifact', side_effect=AssertionError('reload built')):
                        bundle = ProgramBundle(moved)
                        with bundle.prepare(fresh, pool=pool, buffer_checks='native', dispatch='native') as loaded:
                            self.assertEqual(loaded.dependency_plan, graph.dependency_plan)
                            for replay in range(3):
                                unique = {id(fresh[f'{name}{i}']): fresh[f'{name}{i}']
                                          for i, row in enumerate(values) for name in row}
                                if replay:
                                    for array in unique.values():
                                        array[...] = -array
                                loaded._graph.preparation_workspace.fill(0xA5)
                                loaded()
                                for i, (kernel, row) in enumerate(zip(kernels, values)):
                                    inputs = {name: fresh[f'{name}{i}'] for name in row}
                                    expected = kernel.interpret(**inputs)[0]
                                    np.testing.assert_allclose(fresh[f'out{i}'], expected, rtol=3e-3, atol=3e-5)
                            # The reloaded graph remains exportable with the same stage identities.
                            replay_path = moved.with_name(moved.name+'-again')
                            rebound_public = {name: array for name, array in loaded.bindings.items()}
                            export_program(loaded._graph, replay_path, bindings=rebound_public)
                            again = ProgramBundle(replay_path)
                            before = [e['artifact']['library_sha256'] for e in bundle.manifest['shared_preparation']['stages']]
                            after = [e['artifact']['library_sha256'] for e in again.manifest['shared_preparation']['stages']]
                            self.assertEqual(before, after)
                            records.append(dict(backend=backend, dtype=dtype, replays=3, stage_hashes=before,
                                manifest_sha256=file_hash(moved/'program.json'),
                                workspace_bytes=graph.preparation_workspace.nbytes))
                    print('PROGRAM_PREPARATION_BUNDLE_PASS', backend, dtype, flush=True)
        (root/'correctness.json').write_text(json.dumps(dict(status='passed', cases=records,
            timing=False, unchanged_kernels_retimed=False), indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    unittest.main()
