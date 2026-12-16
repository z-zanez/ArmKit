"""Real layout/fusion search and compiler-free replay, separate from vendor gates."""

from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from aks import CpuTopology, Target, TuningDatabase, export_bundle, restore_tuning, tune_cached
from aks.runtime import Compiler
from aks.tuning import load_tuning_report
from examples.tuned_fp32 import tuning_options
from examples.tuned_fp32_layouts import configurations, make_problem, output_buffer, replay
from tests.test_fp32_grid import target


CASES = (
    ('serial', (33,65,47), 'contiguous', False, 1),
    ('transposed-fused', (97,129,65), 'transpose', True, 1),
    ('shared-reverse-fused', (193,257,129), 'reverse', True, 4),
)


class StreamingTuningTests(unittest.TestCase):
    def test_candidate_budget_and_shared_choices(self):
        for backend in ('llvm','c'):
            serial = configurations(target(),backend)
            shared = configurations(target(),backend,threads=4)
            self.assertEqual((len(serial),len(shared)),(14,18))
            self.assertEqual(shared[:14],serial)
            self.assertEqual(len(set(shared)),18)
            self.assertTrue(all(c.schedule.shared_packing for c in shared[14:]))
            self.assertEqual(sum(c.schedule.streaming_packing for c in shared[14:]),2)
        for threads in (0, True, 1.5):
            with self.assertRaises(ValueError): configurations(target(),threads=threads)

    def test_layout_reference_and_guards(self):
        for layout in ('contiguous','transpose','reverse'):
            for fused in (False,True):
                kernel, inputs, reference = make_problem((7,9,11),layout=layout,fused=fused)
                exact = np.zeros((7,9),'f8')
                for k in range(11):
                    exact += inputs['a'][:,k,None].astype('f8')*inputs['b'][None,k,:].astype('f8')
                if fused: exact = np.maximum(exact*.5+inputs['bias']+inputs['row_bias'],0)
                np.testing.assert_array_equal(reference[0],exact)
                np.testing.assert_array_equal(kernel.interpret(**inputs)[0],exact)
                other, fresh, _ = make_problem((7,9,11),layout=layout,fused=fused,salt=1)
                self.assertEqual(kernel.digest,other.digest)
                self.assertFalse(np.array_equal(inputs['a'],fresh['a']))
                self.assertEqual(inputs['a'].strides,fresh['a'].strides)
                if layout == 'transpose': self.assertTrue(inputs['a'].flags.f_contiguous)
                if layout == 'reverse': self.assertEqual(inputs['a'].strides[-1],-8)
        backing, output, touched = output_buffer((7,9))
        output.fill(0)
        np.testing.assert_array_equal(backing[~touched],12345)
        self.assertEqual(output.strides,(72,8))
        with self.assertRaises(ValueError): make_problem((3,4,5),layout='invalid')

    def test_all_new_contracts_lower(self):
        compiler = Compiler.__new__(Compiler)
        compiler.identity = dict(triple='aarch64-linux-gnu',version='BiSheng LLVM 17.0.6')
        for _, shape, layout, fused, threads in CASES:
            kernel, _, _ = make_problem(shape,layout=layout,fused=fused)
            for backend in ('llvm','c'):
                for config in configurations(target(),backend,threads=threads):
                    compiler.inspect(kernel,schedule=config.schedule,backend=backend,target=target())

    def test_serial_replay_uses_library_schedule_not_parallel_attribute(self):
        config = configurations(target())[0]
        spec = dict(shape=(7,9,11),layout='reverse',fused=True)
        kernel, _, _ = make_problem(**spec)
        def prepare(*, outputs, workspace, **inputs):
            def call():
                outputs[0][...] = kernel.interpret(**inputs)[0]
                return outputs
            return call
        # Serial bundles deliberately have no public parallel schedule attribute.
        metadata = dict(schedule=config.schedule.to_dict())
        manifest = dict(kind='serial',children=['only'],libraries={'only':dict(artifact=dict(metadata=metadata))})
        bundle = SimpleNamespace(manifest=manifest,
            load=lambda **kwargs:SimpleNamespace(workspace_bytes=0,prepare=prepare))
        with patch('examples.tuned_fp32_layouts.OperatorBundle',return_value=bundle):
            self.assertEqual(replay('unused',spec),dict(correct=True,changed_inputs=3,guards=True,
                                                       schedule=config.schedule.to_dict()))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1','scheduled native job required')
class NativeStreamingTuningTests(unittest.TestCase):
    def test_search_restore_fresh_inputs_and_aot(self):
        from aks.pool import NativePool
        original = os.sched_getaffinity(0)
        self.addCleanup(os.sched_setaffinity,0,original)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get('AKS_TEST_ARTIFACTS',temporary))/'streaming-tuning'
            root.mkdir(parents=True)
            rows = []
            resume_index = (json.loads(Path(os.environ['AKS_STREAMING_TUNING_INDEX']).read_text())
                            if os.environ.get('AKS_STREAMING_TUNING_INDEX') else {})
            for name, shape, layout, fused, threads in CASES:
                os.sched_setaffinity(0,original)
                cpus = CpuTopology.host().select(threads,policy='compact')
                os.sched_setaffinity(0,cpus)
                for backend in ('llvm','c'):
                    case = root/(name+'-'+backend)
                    resumed = case.name in resume_index
                    if resumed:
                        shutil.copytree(Path(os.environ['AKS_STREAMING_TUNING_RESUME'])/case.name,case)
                        report_path = case/'search.json'
                        checksum = hashlib.sha256(report_path.read_bytes()).hexdigest()
                        self.assertEqual(checksum,resume_index[case.name]['report_sha256'])
                        report = load_tuning_report(report_path)
                        reused_aot = 'aot_sha256' in resume_index[case.name]
                        if reused_aot:
                            self.assertEqual(hashlib.sha256((case/'aot.json').read_bytes()).hexdigest(),
                                             resume_index[case.name]['aot_sha256'])
                        else:
                            # Rebuild only missing exports from the immutable compilation cache;
                            # a changed host does not permit restoring old timing policies.
                            compiler = Compiler(cache_dir=case/'kernels')
                            context = NativePool(threads,cpus=cpus,compiler=compiler) if threads>1 else nullcontext(None)
                            with context as pool:
                                platform = pool.target if pool else Target.host()
                                kernel,_,_ = make_problem(shape,layout=layout,fused=fused)
                                configs = configurations(platform,backend,threads=threads)
                                with patch('subprocess.run',side_effect=AssertionError('completed candidate recompiled')):
                                    for index,c in enumerate(configs):
                                        exe = compiler.build(kernel,schedule=c.schedule,backend=backend,target=platform,
                                                             pool=pool if c.schedule.threads>1 else None)
                                        export_bundle(exe,case/f'candidate-{index}')
                            selection = dict(spec=dict(shape=shape,layout=layout,fused=fused),
                                             bundle=f"candidate-{report['selected']}")
                            (case/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
                            subprocess.run([sys.executable,'-m','examples.tuned_fp32_layouts',
                                '--directory',str(case),'--replay'],check=True)
                        rows.append(dict(name=name,backend=backend,spec=dict(shape=shape,layout=layout,fused=fused),
                            threads=threads,cpus=report['context']['cpus'],execution_cpus=list(cpus),
                            candidates=len(report['candidates']),selected=report['selected'],
                            capacity=report['workspace_policy']['capacity_bytes'],restored=False,database_hit=False,
                            guards=True,workspace_poisoned=True,mutation_replays=3,fresh_process=True,
                            reused_search=True,reused_aot=reused_aot,source_report_sha256=checksum))
                        continue
                    else:
                        case.mkdir()
                    compiler = Compiler(cache_dir=case/'kernels')
                    context = NativePool(threads,cpus=cpus,compiler=compiler) if threads>1 else nullcontext(None)
                    with context as pool:
                        platform = pool.target if pool else Target.host()
                        spec = dict(shape=shape,layout=layout,fused=fused)
                        kernel, inputs, reference = make_problem(**spec)
                        configs = configurations(platform,backend,threads=threads)
                        capacity = max(compiler.inspect(kernel,schedule=c.schedule,backend=backend,
                            target=platform).workspace_bytes for c in configs)
                        scratch = np.full(capacity+128,165,'u1')
                        backing, output, touched = output_buffer(shape[:2])
                        options = tuning_options(compiler,platform,(output,),scratch[64:-64],max_candidates=len(configs))
                        options['pool'] = pool
                        database = TuningDatabase(case/'policies.sqlite3')
                        result = tune_cached(kernel,inputs,configs,database=database,reference=reference,**options)
                        self.assertFalse(result.reused)
                        self.assertEqual([c['status'] for c in result.report['candidates']],['measured']*len(configs))
                        result.save(case/'search.json')
                        # Export exactly the measured candidates, never rebuilding after search.
                        with patch('subprocess.run',side_effect=AssertionError('export rebuilt')):
                            for index,c in enumerate(configs):
                                exe = compiler.build(kernel,schedule=c.schedule,backend=backend,target=platform,
                                                     pool=pool if c.schedule.threads>1 else None)
                                export_bundle(exe,case/f'candidate-{index}')
                        _, fresh, expected = make_problem(**spec,salt=1)
                        fresh_backing, fresh_output, fresh_touched = output_buffer(shape[:2])
                        fresh_scratch = np.full(capacity+128,165,'u1')
                        fresh_options = {**options,'workspace':fresh_scratch[64:-64],'outputs':(fresh_output,)}
                        restore_options = {k:v for k,v in fresh_options.items() if k not in
                            ('rounds','repetitions','warmups','max_candidates','max_seconds','preflight','policy')}
                        with patch('subprocess.run',side_effect=AssertionError('restore rebuilt')), \
                             patch('aks.tuning.time.perf_counter_ns',side_effect=AssertionError('restore retimed')), \
                             patch('aks.tuning_database.tune',side_effect=AssertionError('database searched')):
                            restored = restore_tuning(case/'search.json',kernel,fresh,configs,reference=expected,**restore_options)
                            cached = tune_cached(kernel,fresh,configs,database=database,reference=expected,**fresh_options)
                        self.assertTrue(restored.reused and cached.reused)
                        self.assertEqual(cached.report,result.report)
                        np.testing.assert_array_equal(fresh_output,expected[0])
                        for key in fresh:
                            fresh[key][...] *= -1
                            fresh_scratch[64:-64].fill(0xA5)
                            np.testing.assert_array_equal(restored.call()[0],kernel.interpret(**fresh)[0])
                        for storage, mask in ((backing,touched),(fresh_backing,fresh_touched)):
                            np.testing.assert_array_equal(storage[~mask],12345)
                        for storage in (scratch,fresh_scratch):
                            np.testing.assert_array_equal(storage[:64],165)
                            np.testing.assert_array_equal(storage[-64:],165)
                        selected = result.report['selected']
                        selection = dict(spec=spec,bundle=f'candidate-{selected}')
                        (case/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
                        subprocess.run([sys.executable,'-m','examples.tuned_fp32_layouts',
                            '--directory',str(case),'--replay'],check=True)
                        rows.append(dict(name=name,backend=backend,spec=spec,threads=threads,cpus=list(cpus),
                            candidates=len(configs),selected=selected,capacity=capacity,
                            restored=True,database_hit=True,guards=True,workspace_poisoned=True,
                            mutation_replays=len(fresh),fresh_process=True))
                        rows[-1]['reused_search'] = resumed
                        rows[-1]['reused_aot'] = False
            (root/'cases.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__ == '__main__': unittest.main()
