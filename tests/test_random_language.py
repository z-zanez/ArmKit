"""Counter RNG against arbitrary-precision arithmetic and published vectors."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import aks
from aks import Kernel, Schedule, arange, input_tensor, jit, kernel, load_function, rand, randint, select
from aks.ir import as_tensor
from aks.partition import partition
from aks.random import _multiply_high_low, _philox
from test_auto_schedule import TARGET, offline_compiler


def reference_words(counter, key):
    mask = 2**32 - 1
    words, keys = [int(x) & mask for x in counter], [int(x) & mask for x in key]
    for _ in range(10):
        a, b = words[0] * 0xd2511f53, words[2] * 0xcd9e8d57
        words = [(b >> 32) ^ words[1] ^ keys[0], b & mask,
                 (a >> 32) ^ words[3] ^ keys[1], a & mask]
        keys = [(keys[0] + 0x9e3779b9) & mask, (keys[1] + 0xbb67ae85) & mask]
    return tuple(words)


def reference(seed, offsets):
    words = np.array([reference_words((int(i), 0, 0, 0), (int(seed), 0))[0]
                      for i in offsets.flat], dtype='u4').reshape(offsets.shape)
    return words.view('i4'), (words >> 8).astype('f4') * np.float32(2**-24)


@kernel
def samples(seed, offsets):
    return randint(seed, offsets), aks.rand(seed, offsets)


@kernel
def dropout(x, seed, base):
    offsets = arange(x.shape[0]) + base
    keep = rand(seed, offsets) >= .25
    return select(keep, x * (1. / .75), 0.)


class RandomLanguageTests(unittest.TestCase):
    def test_known_vectors(self):
        # Random123 tests/kat_vectors: Philox4x32, 10 rounds, all-zero/all-one.
        vectors = (((0,)*4, (0,)*2, (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8)),
                   ((-1,)*4, (-1,)*2, (0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd)))
        for counter, key, expected in vectors:
            self.assertEqual(reference_words(counter, key), expected)
            graph = Kernel('known', _philox(tuple(as_tensor(v, 'i32') for v in counter),
                                            tuple(as_tensor(v, 'i32') for v in key)))
            actual = tuple(int(x) & 0xffffffff for x in graph.interpret())
            self.assertEqual(actual, expected)

    def test_limb_multiply(self):
        boundaries = np.array([-2147483648, -2147483647, -65536, -1, 0, 1, 65535, 65536, 2147483647], 'i4')
        values = np.concatenate((boundaries, np.random.default_rng(29).integers(-2**31, 2**31, 1024, dtype='i4')))
        x = input_tensor('x', values.shape, 'i32')
        for multiplier in (0xd2511f53, 0xcd9e8d57):
            actual = Kernel('product', _multiply_high_low(x, multiplier)).interpret(x=values)
            products = [int(v) % 2**32 * multiplier for v in values]
            for part, shift in zip(actual, (32, 0)):
                expected = np.array([(v >> shift) & 0xffffffff for v in products], 'u4').view('i4')
                np.testing.assert_array_equal(part, expected)

    def test_reference_serialization_and_noncontiguous_offsets(self):
        for shape in ((), (0,), (35,), (3, 7)):
            count = int(np.prod(shape))
            offsets = (np.arange(count, dtype='i4')-10).reshape(shape)
            if shape: offsets = offsets[..., ::-1]
            graph = samples.trace(input_tensor('seed', (), 'i32'), input_tensor('offsets', shape, 'i32'))
            for seed in (-2147483648, -1, 0, 1, 2147483647):
                expected = reference(seed, offsets)
                for current in (graph, Kernel.from_json(graph.to_json())):
                    for actual, wanted in zip(current.interpret(seed=np.array(seed, 'i4'), offsets=offsets), expected):
                        np.testing.assert_array_equal(actual, wanted)
        bits = randint(0, 0)
        self.assertEqual(int(Kernel('static', bits).interpret()[0]), 0x6627e8d5)

    def test_partition_and_repeatability(self):
        x, seed, base = input_tensor('x', (131,)), input_tensor('seed', (), 'i32'), input_tensor('base', (), 'i32')
        graph = dropout.trace(x, seed, base)
        data = np.arange(131, dtype='f4') / 32
        bindings = dict(x=data, seed=np.array(7, 'i4'), base=np.array(97, 'i4'))
        wanted = np.where(reference(7, np.arange(131, dtype='i4')+97)[1] >= .25, data * np.float32(1/.75), 0.)
        for rows in (7, 32, 128):
            plan = partition(graph, Schedule(threads=2, task_rows=rows))
            actual = np.empty_like(data)
            for task in reversed(plan.tasks):
                plan.output_view(actual, task)[...] = task.kernel.interpret(**task.bind(bindings))[0]
            np.testing.assert_array_equal(actual, wanted)

    def test_invalid_inputs_and_source_location(self):
        for value in (True, 1., -2**31-1, 2**31, input_tensor('bad', (), 'f32')):
            for operation in (rand, randint):
                with self.assertRaises(TypeError): operation(value, 0)
                with self.assertRaises(TypeError): operation(0, value)
        with self.assertRaisesRegex(TypeError, 'scalar'): rand(input_tensor('seed', (2,), 'i32'), 0)
        with self.assertRaises(aks.FrontendError) as error:
            samples.trace(input_tensor('seed', (), 'f32'), input_tensor('offsets', (5,), 'i32'))
        self.assertTrue(error.exception.filename.endswith('test_random_language.py'))

    def test_both_codegen_paths(self):
        compiler = offline_compiler()
        graph = samples.trace(input_tensor('seed', (), 'i32'), input_tensor('offsets', (35,), 'i32'))
        for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
            for backend in ('llvm', 'c'):
                source, _, _ = compiler._source(graph, backend, schedule, TARGET)
                self.assertTrue(source)
                if backend == 'llvm':
                    from llvmlite import binding
                    binding.parse_assembly(source).verify()

    def test_deep_shared_expressions_stay_compact(self):
        compiler = offline_compiler()
        for length in (1, 131):
            graph = dropout.trace(input_tensor('x', (length,)), input_tensor('seed', (), 'i32'),
                                  input_tensor('base', (), 'i32'))
            for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                for backend in ('llvm', 'c'):
                    source, _, _ = compiler._source(graph, backend, schedule, TARGET)
                    self.assertLess(len(source), 300000)
                    if backend == 'llvm':
                        from llvmlite import binding
                        binding.parse_assembly(source).verify()


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled Arm execution')
class NativeRandomLanguageTests(unittest.TestCase):
    def test_singleton_scalar_and_broadcast_axes(self):
        from aks.runtime import Compiler
        compiler = Compiler()
        seed = np.array(-1, 'i4')
        for shape in ((1,), (1, 35), (5, 1)):
            offsets = (np.arange(np.prod(shape), dtype='i4') - 7).reshape(shape)
            for backend in ('llvm', 'c'):
                for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                    with jit(samples, compiler=compiler, backend=backend, schedule=schedule) as program:
                        for actual, wanted in zip(program(seed, offsets), reference(int(seed), offsets)):
                            np.testing.assert_array_equal(actual, wanted)
        print('NATIVE_RANDOM_SINGLETON_PASS', flush=True)

    def test_values_replay_and_compiler_free_load(self):
        from aks.runtime import Compiler
        compiler = Compiler()
        for backend in ('llvm', 'c'):
            for schedule in (Schedule(), Schedule(matrix_engine='sve', tile=(1, 32, 1))):
                offsets = (np.arange(105, dtype='i4')-50).reshape(3, 35)[:, ::-1]
                offsets[0, :3] = (-2147483648, 2147483647, -1)
                seed = np.array(0, 'i4')
                with jit(samples, compiler=compiler, backend=backend, schedule=schedule) as program:
                    with program.prepare(seed, offsets) as call:
                        for value in (0, -1, 2147483647, -2147483648):
                            seed[...] = value
                            for actual, wanted in zip(call(), reference(value, offsets)):
                                np.testing.assert_array_equal(actual, wanted)
                        with tempfile.TemporaryDirectory() as directory:
                            destination = Path(directory)/'rng'
                            call.export(destination)
                            with patch.object(Compiler, '__init__', side_effect=AssertionError('compiler on load')):
                                with load_function(destination) as loaded:
                                    for actual, wanted in zip(loaded(seed, offsets), reference(int(seed), offsets)):
                                        np.testing.assert_array_equal(actual, wanted)
                print('NATIVE_RANDOM_VALUES_PASS', backend, schedule.matrix_engine, flush=True)

    def test_parallel_dropout_and_tail(self):
        from aks.runtime import Compiler
        compiler = Compiler()
        for backend in ('llvm', 'c'):
            for length in (0, 1, 131):
                x = np.arange(length, dtype='f4') / 32
                seed, base = np.array(7, 'i4'), np.array(97, 'i4')
                expected = np.where(reference(7, np.arange(length, dtype='i4')+97)[1] >= .25,
                                    x*np.float32(1/.75), 0.)
                with jit(dropout, compiler=compiler, backend=backend,
                         schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1), threads=2, task_rows=32)) as program:
                    for _ in range(2): np.testing.assert_array_equal(program(x, seed, base), expected)
            print('NATIVE_RANDOM_PARALLEL_PASS', backend, flush=True)


if __name__ == '__main__': unittest.main()
