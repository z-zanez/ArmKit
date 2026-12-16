from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from aks import ExecutionResources, Kernel, Schedule, Target, input_tensor
from aks.cache_locality import private_l2_bytes
from aks.compilation_reuse import compilation_scope, emission_replay_scope, reuse_emission
from aks.resources import compilation_resources, current_resources, resources_from_metadata
from aks.runtime import Compiler

TARGET = Target('aarch64-linux-gnu',features=('sve','sme'),sve_bits=512,sme_bits=512)


class CompilationResourcesTests(unittest.TestCase):
    def test_lowered_program_retains_resources_after_scope(self):
        from aks.arm_pipeline import planned_arm_program
        from aks.arm_codegen import VectorCEmitter
        compiler = Compiler.__new__(Compiler)
        compiler.identity = {'triple': 'aarch64-linux-gnu', 'version': 'BiSheng 17.0.6'}
        kernel = Kernel('resource_metadata', input_tensor('x', (128,)) + 1)
        schedule = Schedule(matrix_engine='sve', tile=(1, 64, 1))
        for cache in (None, 262144, 786432):
            resources = ExecutionResources(TARGET, 4, cache)
            with compilation_resources(resources):
                program = planned_arm_program(kernel, 'c', schedule, TARGET)
            with patch('aks.target.Target.host', side_effect=AssertionError('host query')):
                source = VectorCEmitter().emit(program)
                metadata = compiler._source_metadata(program, 'c', TARGET, source)
                self.assertEqual(resources_from_metadata(metadata), resources)
                with compilation_resources(resources_from_metadata(metadata)):
                    reconstructed = compiler._source(kernel, 'c', schedule, TARGET)
            self.assertEqual(reconstructed[0], source)
            self.assertEqual(reconstructed[2]['execution_resources'], resources.to_dict())
        self.assertIsNone(resources_from_metadata({}))
        with self.assertRaises(ValueError):
            resources_from_metadata({'execution_resources': {'workers': 0}})

    def test_unknown_nested_and_exception_restore(self):
        known = ExecutionResources(TARGET,4,786432)
        unknown = ExecutionResources(TARGET,4,None)
        with patch('aks.target.Target.host',side_effect=AssertionError('host query')):
            with compilation_resources(known):
                self.assertEqual(private_l2_bytes(TARGET),786432)
                with self.assertRaisesRegex(RuntimeError,'failure'):
                    with compilation_resources(unknown):
                        self.assertIsNone(private_l2_bytes(TARGET))
                        raise RuntimeError('failure')
                self.assertIs(current_resources(),known)
                self.assertIsNone(private_l2_bytes(Target('other-target')))
        self.assertIsNone(current_resources())


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm required')
class NativeResourceExportTests(unittest.TestCase):
    def test_shared_fp64_bundle_uses_saved_cache_budget(self):
        import numpy as np
        from aks import CpuTopology
        from aks.pool import NativePool
        from aks.bundle import OperatorBundle
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'resource-export'
        compiler = Compiler(cache_dir=root / 'cache')
        cpus = CpuTopology.host().select(2, policy='single-numa')
        with NativePool(2, cpus=cpus, compiler=compiler) as pool:
            if 'sme-fa64' not in pool.target.features:
                self.skipTest('requires SME FA64')
            resources = ExecutionResources(pool.target, 2, 65536)
            kernel = Kernel('saved_cache', input_tensor('a', (128, 1024), 'f64') @
                            input_tensor('b', (1024, 64), 'f64'))
            schedule = Schedule(matrix_engine='sme', tile=(16, 16, 32),
                threads=2, shared_packing=True, task_shape=(64, 64), task_policy='static')
            rng = np.random.default_rng(20261111)
            a = rng.integers(-2, 3, (128, 1024)).astype('f8')
            b = rng.integers(-2, 3, (1024, 64)).astype('f8')
            for backend in ('c', 'llvm'):
                with compilation_scope(compiler, resources=resources, lowering=True):
                    artifact = compiler.compile(kernel, backend=backend, schedule=schedule, target=pool.target)
                with patch('aks.cache_locality._private_l2_for_affinity',
                           side_effect=AssertionError('load queried host cache')):
                    directory = root / backend
                    artifact.export(directory)
                    bundle = OperatorBundle(directory)
                    with patch.object(Compiler, '__init__', side_effect=AssertionError('load compiled')):
                        executable = bundle.load(pool=pool)
                    for sign in (1, -1):
                        values = a * sign
                        np.testing.assert_array_equal(executable(a=values, b=b)[0], values @ b)
                print('RESOURCE_EXPORT_PASS', backend, flush=True)


class ResourceReplayTests(unittest.TestCase):
    def test_threads_do_not_share_resource_context(self):
        barrier=Barrier(2)
        def run(size):
            with compilation_resources(ExecutionResources(TARGET,2,size)):
                barrier.wait(timeout=5)
                return private_l2_bytes(TARGET)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(run,size) for size in (262144,786432)]
            self.assertEqual([f.result() for f in futures],[262144,786432])
        self.assertIsNone(current_resources())

    def test_emission_replay_keys_include_resources(self):
        compiler=Compiler.__new__(Compiler)
        compiler.identity={'triple':'aarch64-linux-gnu','version':'test'}
        kernel=Kernel('resources',input_tensor('x',(16,)))
        schedule=Schedule()
        calls=[]
        @reuse_emission('resource-test',clone=lambda value:value)
        def emit(compiler,kernel,backend,schedule,target):
            value=private_l2_bytes(target)
            calls.append(value)
            return value
        with emission_replay_scope(compiler) as replay:
            for size in (262144,786432,262144):
                resources=ExecutionResources(TARGET,4,size)
                with compilation_scope(compiler,replay=replay,resources=resources):
                    self.assertEqual(emit(compiler,kernel,'c',schedule,TARGET),size)
                    self.assertEqual(emit(compiler,kernel,'c',schedule,TARGET),size)
                    with compilation_scope(compiler):
                        self.assertIs(current_resources(),resources)
            self.assertEqual(calls,[262144,786432])
        self.assertIsNone(current_resources())
