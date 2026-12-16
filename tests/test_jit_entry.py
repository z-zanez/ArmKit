from dataclasses import FrozenInstanceError
import gc
import hashlib
import os
import tempfile
import unittest
from unittest.mock import Mock, patch
import weakref

import numpy as np

from aks import Kernel, Schedule, Target, Tensor, input_tensor
from aks.runtime import JITKernel


def native_schedule(engine, target):
    tile = ((1, target.sve_bits // 16, 1) if engine == 'sve' else
            (target.sme_bits // 32, target.sme_bits // 16, 32) if engine == 'sme' else
            (16, 32, 32))
    return Schedule(matrix_engine=engine, tile=tile)


class KernelIdentityTests(unittest.TestCase):
    def test_native_fixture_schedules_lower_without_a_compiler(self):
        from aks.arm import lower_sme, lower_sve
        kernel = Kernel('fixture', input_tensor('a', (3, 7)) @ input_tensor('b', (7, 5)))
        for bits in (128, 256, 512):
            target = Target('aarch64-linux-gnu', features=('sve', 'sve2', 'sme', 'sme-f32f32'),
                            sve_bits=bits, sme_bits=bits)
            for engine, lower in [('sve', lower_sve), ('sme', lower_sme)]:
                lower(kernel, native_schedule(engine, target), target)

    def test_structure_is_immutable(self):
        x = input_tensor('x', (3,))
        kernel = Kernel('fixed', x + 1)
        for name in ('name', 'inputs', 'outputs', 'nodes', 'digest', 'is_concrete'):
            with self.assertRaises(FrozenInstanceError): setattr(kernel, name, None)
        self.assertIsInstance(kernel.nodes, tuple)
        with self.assertRaises(AttributeError): kernel.nodes.append(x)
        with self.assertRaises(TypeError): Kernel('mutable_args', Tensor('add', x.type, [x, x]))
        with self.assertRaises(TypeError): Kernel('mutable_attrs', Tensor('input', x.type, attrs=[('name', 'x')]))
        with self.assertRaises(TypeError): Kernel('mutable_pair', Tensor('input', x.type, attrs=(["name", "x"],)))

    def test_digest_is_cached_and_serialization_unchanged(self):
        kernel = Kernel('stable', input_tensor('x', ('N',)) + 1)
        expected = hashlib.sha256(kernel.to_json().encode()).hexdigest()
        original = Kernel.to_json
        with patch.object(Kernel, 'to_json', autospec=True, side_effect=original) as serialize:
            self.assertEqual(kernel.digest, expected)
            self.assertEqual(kernel.digest, expected)
            self.assertEqual(serialize.call_count, 1)
        self.assertEqual(Kernel.from_json(kernel.to_json()).digest, expected)

    def test_concrete_binding_reuses_graph_but_checks_every_input(self):
        kernel = Kernel('fixed', input_tensor('x', (3,)) + 1)
        x = np.ones(3, np.float32)
        with patch.object(Kernel, 'specialize', side_effect=AssertionError('rebuild')):
            self.assertIs(kernel.bind({'x': x}), kernel)
            self.assertIs(kernel.bind({'x': x[::-1]}), kernel)
            for values, error in [({}, ValueError), ({'x': x, 'other': x}, ValueError),
                                  ({'x': [1, 2, 3]}, TypeError),
                                  ({'x': x.astype(np.float64)}, TypeError),
                                  ({'x': x.astype('>f4')}, TypeError),
                                  ({'x': x[:, None]}, ValueError), ({'x': x[:2]}, ValueError)]:
                with self.assertRaises(error): kernel.bind(values)

    def test_symbolic_derived_and_output_only_dimensions(self):
        x = input_tensor('x', ('N',))
        kernel = Kernel('slice', x[::-2])
        self.assertFalse(kernel.is_concrete)
        concrete = kernel.bind({'x': np.ones(7, np.float32)})
        self.assertTrue(concrete.is_concrete)
        self.assertEqual(concrete.outputs[0].shape, (4,))
        orphan = Kernel('orphan', input_tensor('x', (6,)).reshape(('M',)))
        self.assertFalse(orphan.is_concrete)
        with self.assertRaises(KeyError): orphan.bind({'x': np.ones(6, np.float32)})

    def test_empty_and_scalar(self):
        for shape in [(), (0,), (2, 0)]:
            kernel = Kernel('empty_scalar', input_tensor('x', shape) + 1)
            self.assertIs(kernel.bind({'x': np.ones(shape, np.float32)}), kernel)


class JITEntryTests(unittest.TestCase):
    def make(self):
        x, y = input_tensor('x', ('M', 'K')), input_tensor('y', ('K', 'N'))
        compiler = Mock()
        compiler.build.return_value = lambda **kwargs: kwargs
        return JITKernel(Kernel('jit_cache', x @ y), compiler=compiler), compiler

    def test_warm_shape_avoids_rebuilding_and_hashing(self):
        jit, compiler = self.make()
        x, y = np.ones((3, 4), np.float32), np.ones((4, 5), np.float32)
        jit(x=x, y=y)
        out, scratch = np.empty((3, 5), np.float32), np.empty(1, np.uint8)
        with patch.object(Kernel, 'specialize', side_effect=AssertionError('rebuild')), \
             patch.object(Kernel, 'to_json', side_effect=AssertionError('serialize')):
            result = jit(y=y[::-1], x=x[:, ::-1], outputs=(out,), workspace=scratch)
        self.assertIs(result['outputs'][0], out)
        self.assertIs(result['workspace'], scratch)
        self.assertEqual(result['x'].strides, x[:, ::-1].strides)
        self.assertEqual(compiler.build.call_count, 1)

    def test_changed_shapes_and_cache_clear(self):
        jit, compiler = self.make()
        for m in [3, 0, 7, 3]:
            jit(x=np.ones((m, 4), np.float32), y=np.ones((4, 5), np.float32))
        self.assertEqual(compiler.build.call_count, 3)
        self.assertEqual(len(jit.specializations), 3)
        jit.specializations.clear()
        jit(x=np.ones((3, 4), np.float32), y=np.ones((4, 5), np.float32))
        self.assertEqual(compiler.build.call_count, 4)

    def test_invalid_warm_inputs_do_not_hit_cache(self):
        jit, compiler = self.make()
        x, y = np.ones((3, 4), np.float32), np.ones((4, 5), np.float32)
        jit(x=x, y=y)
        for values, error in [({'x': x}, ValueError), ({'x': x, 'y': y, 'z': x}, ValueError),
                              ({'x': x.astype(np.int32), 'y': y}, TypeError),
                              ({'x': x, 'y': y[:3]}, ValueError),
                              ({'x': x.ravel(), 'y': y}, ValueError),
                              ({'x': x.tolist(), 'y': y}, TypeError)]:
            with self.assertRaises(error): jit(**values)
        self.assertEqual(compiler.build.call_count, 1)

    def test_replacing_kernel_does_not_reuse_wrong_graph(self):
        jit, compiler = self.make()
        x, y = np.ones((3, 4), np.float32), np.ones((4, 5), np.float32)
        jit(x=x, y=y)
        original = jit.kernel
        jit.kernel = Kernel(original.name, original.outputs[0] + 1)
        jit(x=x, y=y)
        self.assertEqual(compiler.build.call_count, 2)
        jit.kernel = Kernel.from_json(original.to_json())
        jit(x=x, y=y)
        self.assertEqual(compiler.build.call_count, 2)

    def test_failed_build_does_not_publish_entry(self):
        jit, compiler = self.make()
        compiler.build.side_effect = RuntimeError('failed compiler')
        values = dict(x=np.ones((3, 4), np.float32), y=np.ones((4, 5), np.float32))
        with self.assertRaises(RuntimeError): jit(**values)
        self.assertFalse(jit.specializations)
        self.assertFalse(jit._specialization_keys)
        compiler.build.side_effect = None
        jit(**values)
        self.assertEqual(compiler.build.call_count, 2)

    def test_cache_does_not_retain_input_arrays(self):
        jit, _ = self.make()
        x, y = np.ones((3, 4), np.float32), np.ones((4, 5), np.float32)
        refs = weakref.ref(x), weakref.ref(y)
        jit(x=x, y=y)
        del x, y
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'requires scheduled native environment')
class NativeJITEntryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.compiler = Compiler(cache_dir=cls.temp.name)
        cls.target = Target.host()

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_real_symbolic_calls_views_and_reused_outputs(self):
        for backend in ('llvm', 'c'):
            for engine in ('scalar', 'sve', 'sme'):
                x, y = input_tensor('x', ('M', 'K')), input_tensor('y', ('K', 'N'))
                jit = JITKernel(Kernel('native_jit', x @ y), compiler=self.compiler,
                                backend=backend, schedule=native_schedule(engine, self.target))
                for m, k, n in [(3, 7, 5), (17, 19, 11), (0, 7, 5), (3, 7, 5)]:
                    a = np.arange(m*k, dtype=np.float32).reshape(m, k) / 100
                    b = np.arange(k*n, dtype=np.float32).reshape(k, n) / 100
                    expected = a.astype(np.float64) @ b.astype(np.float64)
                    out = np.full((m, n), np.nan, np.float32)
                    np.testing.assert_allclose(jit(x=a, y=b, outputs=(out,))[0], expected, rtol=2e-5, atol=1e-6)
                    out.fill(np.nan)
                    np.testing.assert_allclose(jit(y=b[::-1], x=a[:, ::-1], outputs=(out,))[0], expected,
                                               rtol=2e-5, atol=1e-6)
                    with self.assertRaises(ValueError): jit(x=a, y=b, outputs=(out.T,))
                    with self.assertRaises(TypeError): jit(x=a.astype(np.int32), y=b)
                self.assertEqual(len(jit.specializations), 3)


if __name__ == '__main__': unittest.main()
