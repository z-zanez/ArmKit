"""Generated indices must not depend on caller-created index arrays."""

import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, Target, arange, input_tensor, jit, kernel
from aks.partition import partition
from test_auto_schedule import TARGET, offline_compiler


@kernel
def shifted_take(x, shift):
    index = arange(x.shape[0]) + shift
    valid = (index >= 0) & (index < x.shape[0])
    return x.gather(index, mask=valid, other=0.)


@kernel
def coordinates(length):
    return arange(length)


CASES = ((0, 0, 1), (0, 35, 1), (17, -19, -3), (-17, 20, 4),
         (2147483639, 2147483648, 1), (-2147483640, -2147483649, -1))


class ArangeTests(unittest.TestCase):
    def test_bounds_empty_roundtrip_and_declared_type(self):
        for args in CASES:
            graph = Kernel('range', arange(*args))
            expected = np.array(list(range(*args)), dtype='i4')
            np.testing.assert_array_equal(graph.interpret()[0], expected)
            np.testing.assert_array_equal(Kernel.from_json(graph.to_json()).interpret()[0], expected)
            self.assertFalse(graph.inputs)
        np.testing.assert_array_equal(coordinates.trace(5).interpret()[0], np.arange(5, dtype='i4'))
        self.assertEqual(arange(2**31).shape, (2**31,))
        for args in ((3.,), (True,), (0, 5, 0), (2**31, 2**31+1), (0, 2**31+1), (-2**31, -2**31-2, -1)):
            with self.assertRaises((ValueError, TypeError)): arange(*args)
        data = Kernel('bad', arange(3)).to_dict()
        data['nodes'][0]['type']['dtype'] = 'f32'
        import json
        with self.assertRaises(ValueError): Kernel.from_json(json.dumps(data))

    def test_views_broadcast_and_masked_gather(self):
        indices = arange(-4, 8).reshape(3, 4).T
        graph = Kernel('views', (indices, indices[:, ::-1], arange(3).reshape(3, 1).broadcast_to((3, 5))))
        expected = np.arange(-4, 8, dtype='i4').reshape(3, 4).T
        actual = graph.interpret()
        np.testing.assert_array_equal(actual[0], expected)
        np.testing.assert_array_equal(actual[1], expected[:, ::-1])
        np.testing.assert_array_equal(actual[2], np.broadcast_to(np.arange(3, dtype='i4')[:, None], (3, 5)))
        for length in (0, 1, 35):
            graph = shifted_take.trace(input_tensor('x', (length,)), input_tensor('shift', (), 'i32'))
            x = np.arange(length, dtype='f4')[::-1]
            for shift in (-40, -2, 0, 3, 40):
                expected = np.array([x[i+shift] if 0 <= i+shift < length else 0 for i in range(length)], 'f4')
                np.testing.assert_array_equal(graph.interpret(x=x, shift=np.array(shift, 'i4'))[0], expected)

    def test_partition_preserves_global_coordinates(self):
        for args in CASES:
            graph = Kernel('global_range', arange(*args))
            plan = partition(graph, Schedule(threads=2, task_rows=4))
            actual = np.empty(graph.outputs[0].shape, 'i4')
            for task in plan.tasks: plan.output_view(actual, task)[...] = task.kernel.interpret(**task.bind({}))[0]
            np.testing.assert_array_equal(actual, np.array(list(range(*args)), 'i4'))

    def test_scalar_and_sve_emitters(self):
        compiler = offline_compiler()
        graphs = [Kernel('range', arange(*args)) for args in CASES]
        graphs += [shifted_take.trace(input_tensor('x', (35,)), input_tensor('shift', (), 'i32')),
                   Kernel('views', arange(12).reshape(3, 4).T)]
        for graph in graphs:
            for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                for backend in ('llvm', 'c'):
                    source, _, _ = compiler._source(graph, backend, schedule, TARGET)
                    if backend == 'llvm':
                        from llvmlite import binding
                        binding.parse_assembly(source).verify()
                    self.assertNotIn('numpy', source)
        source, _, _ = compiler._source(Kernel('range', arange(35)), 'c',
            Schedule(matrix_engine='sve', tile=(1, 32, 1)), TARGET)
        self.assertIn('svindex_s32', source)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled Arm execution')
class NativeArangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temporary = tempfile.TemporaryDirectory()
        cls.compiler = Compiler(cache_dir=Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temporary.name))/'arange')
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temporary.cleanup()

    def test_generated_ranges_and_views(self):
        graphs = [(Kernel('range', arange(*args)), np.array(list(range(*args)), 'i4')) for args in CASES]
        graphs += [(Kernel('views', arange(12).reshape(3, 4).T), np.arange(12, dtype='i4').reshape(3, 4).T)]
        count = 0
        for graph, expected in graphs:
            for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits//16, 1))):
                for backend in ('llvm', 'c'):
                    exe = self.compiler.build(graph, schedule=schedule, backend=backend, target=self.target)
                    np.testing.assert_array_equal(exe()[0], expected)
                    count += 1
        print('NATIVE_ARANGE_PASS', count, flush=True)

    def test_source_jit_runtime_offsets_parallel_and_export(self):
        from aks import OperatorBundle
        from aks.pool import NativePool
        for backend in ('llvm', 'c'):
            function = jit(shifted_take, compiler=self.compiler, target=self.target, backend=backend)
            values, offset = np.arange(35, dtype='f4')[::-1], np.array(-2, 'i4')
            compiled = function.compile(values, offset)
            call = compiled.prepare(values, offset)
            for shift in (-40, -2, 0, 3, 40):
                offset[...] = shift
                expected = np.array([values[i+shift] if 0 <= i+shift < len(values) else 0 for i in range(len(values))], 'f4')
                np.testing.assert_array_equal(call(), expected)
            with tempfile.TemporaryDirectory() as directory:
                destination = Path(directory)/'operator'
                compiled.export(destination)
                loaded = OperatorBundle(destination).load()
                np.testing.assert_array_equal(loaded(**dict(zip(compiled.input_names, (values, offset))))[0], expected)
            factory = jit(coordinates, compiler=self.compiler, target=self.target, backend=backend)
            np.testing.assert_array_equal(factory(35), np.arange(35, dtype='i4'))
            with NativePool(2, compiler=self.compiler) as pool:
                function = jit(shifted_take, compiler=self.compiler, target=self.target, backend=backend, pool=pool,
                    schedule=Schedule(matrix_engine='sve', tile=(1, self.target.sve_bits//16, 1), threads=2, task_rows=8))
                offset[...] = -2
                expected = np.array([values[i-2] if i >= 2 else 0 for i in range(len(values))], 'f4')
                np.testing.assert_array_equal(function(values, offset), expected)
            print('NATIVE_ARANGE_SOURCE_PASS', backend, flush=True)


if __name__ == '__main__': unittest.main()
