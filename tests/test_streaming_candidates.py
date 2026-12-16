from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from aks import Schedule, Target, TuningDatabase, fp32_gemm_candidates, tune_cached
from aks.runtime import Compiler
from examples.tuned_fp32 import configurations, make_problem, tuning_options
from tests.test_fp32_grid import target


class StreamingCandidateTests(unittest.TestCase):
    def test_default_order_and_feature_filter(self):
        for platform in (target(), Target('other'), Target('aarch64-linux-gnu', features=('sve',), sve_bits=256)):
            for backend in ('llvm','c'):
                for threads in (1,2):
                    options = dict(backend=backend,threads=threads,sme_tiles=((1,4),(2,2)),
                                   za_packings=(False,True),rhs_packings=(False,True))
                    original = fp32_gemm_candidates(platform,**options)
                    self.assertEqual(original,fp32_gemm_candidates(platform,streaming_packings=(False,),**options))
                    expanded = fp32_gemm_candidates(platform,streaming_packings=(False,True),**options)
                    self.assertEqual(original,tuple(c for c in expanded if not c.schedule.streaming_packing))
                    self.assertEqual(len(expanded),len(set(expanded)))
                    if 'sme' not in platform.features: self.assertEqual(original,expanded)

    def test_invalid_choices_before_hardware_filter(self):
        for platform in (target(),Target('other')):
            for choices in (None, (), True, (True,True), (0,), (1,), ('true',), {True}, {'on':True}):
                with self.subTest(choices=choices),self.assertRaisesRegex(ValueError,'streaming_packings'):
                    fp32_gemm_candidates(platform,za_packings=(True,),streaming_packings=choices)
            with self.assertRaisesRegex(ValueError,'za_packings'):
                fp32_gemm_candidates(platform,streaming_packings=(True,))

    def test_conditional_expansion_and_explicit_order(self):
        for choices in ((False,True),(True,False),(True,)):
            configs = fp32_gemm_candidates(target(),sme_tiles=((2,2),),za_packings=(False,True),streaming_packings=choices)
            sme = [c.schedule for c in configs if c.schedule.matrix_engine=='sme']
            self.assertEqual([(s.za_pack,s.streaming_packing) for s in sme],[(False,False)]+[(True,v) for v in choices])
            self.assertEqual(sum(c.schedule.matrix_engine=='sve' for c in configs),2)

    def test_serial_shared_and_task_grid_emission(self):
        kernel,_,_ = make_problem((19,37,23))
        compiler = Compiler.__new__(Compiler)
        compiler.identity = dict(triple='aarch64-linux-gnu',version='BiSheng LLVM 17.0.6')
        for bits in (128,512,2048):
            for backend in ('llvm','c'):
                configs = fp32_gemm_candidates(target(bits),backend=backend,threads=2,
                    sme_tiles=((1,4),(2,2)),za_packings=(True,),streaming_packings=(True,),
                    rhs_packings=(False,True),task_axes=(0,1),task_shapes=((16,32),),
                    shared_packings=(False,True),output_layout='strided')
                for config in configs:
                    self.assertEqual(Schedule(**config.schedule.to_dict()),config.schedule)
                    if config.schedule.matrix_engine=='sme':
                        self.assertTrue(config.schedule.streaming_packing)
                        compiler.inspect(kernel,schedule=config.schedule,backend=backend,target=target(bits))

    def test_example_space_and_budget(self):
        platform = target()
        old = configurations(platform)
        new = configurations(platform,include_streaming=True)
        self.assertEqual(len(old),10)
        self.assertEqual(len(new),14)
        self.assertEqual(old,tuple(c for c in new if not c.schedule.streaming_packing))
        for backend in ('llvm','c'):
            # These are the same fixed schedules used in native job 1768305.
            for tile, packed in (((16,64,32),False),((32,32,32),False),((32,32,32),True)):
                schedule = Schedule(matrix_engine='sme',tile=tile,pack_rhs=packed,za_pack=True,streaming_packing=True)
                self.assertEqual(sum(c.schedule==schedule for c in configurations(platform,backend,include_streaming=True)),1)
        opts = tuning_options(None,platform,(),np.empty(128,'u1'),max_candidates=len(new))
        self.assertEqual(opts['max_candidates'],14)
        self.assertEqual(tuning_options(None,platform,(),np.empty(128,'u1'))['max_candidates'],10)
        with self.assertRaises(ValueError): configurations(platform,include_streaming=1)

    def test_policy_cache_distinguishes_option_and_rechecks_values(self):
        # Exercise real report/SQLite/restore code; executable and clock are test doubles.
        kernel,inputs,reference = make_problem((3,5,7))
        configs = tuple(c for c in fp32_gemm_candidates(target(),sme_tiles=((1,1),),
            za_packings=(True,),streaming_packings=(False,True)) if c.schedule.matrix_engine=='sme')
        clock, builds = [0], []
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory)/'stub.so'
            library.write_bytes(b'test-double-not-native')
            def build(kernel, *, schedule, **kwargs):
                builds.append(schedule)
                def prepare(*, outputs, **values):
                    def call():
                        clock[0] += 100 if schedule.streaming_packing else 200
                        outputs[0][:] = values['a'].astype('f8') @ values['b'].astype('f8')
                        return outputs
                    return call
                return SimpleNamespace(workspace_bytes=0,library=library,prepare=prepare)
            compiler = SimpleNamespace(identity={'compiler':'test-double'},build=build)
            database = TuningDatabase(Path(directory)/'policies.sqlite3')
            opts = dict(database=database,compiler=compiler,target=Target.host(),reference=reference,
                        rounds=6,repetitions=1,warmups=0,rtol=0,atol=0,environment={'memory':'mock'})
            with patch('aks.tuning.time.perf_counter_ns',side_effect=lambda:clock[0]):
                result = tune_cached(kernel,inputs,configs,**opts)
                self.assertTrue(result.configuration.schedule.streaming_packing)
                builds.clear()
                _,fresh,fresh_reference = make_problem((3,5,7),salt=1)
                with patch('aks.tuning_database.tune',side_effect=AssertionError('cache researched')):
                    restored = tune_cached(kernel,fresh,configs,**{**opts,'reference':fresh_reference})
                self.assertTrue(restored.reused)
                self.assertEqual(builds,[result.configuration.schedule])
                np.testing.assert_array_equal(restored.call()[0],fresh_reference[0])
                self.assertEqual(restored.cache_key,result.cache_key)
                single = tune_cached(kernel,inputs,configs[:1],**opts)
                self.assertFalse(single.reused)
                self.assertNotEqual(single.cache_key,result.cache_key)
                self.assertFalse(single.configuration.schedule.streaming_packing)
                reopened = TuningDatabase(Path(directory)/'policies.sqlite3').lookup(result.cache_key)
                self.assertEqual(reopened.report,result.report)


if __name__=='__main__': unittest.main()
