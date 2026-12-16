"""Dtype descriptor reuse must preserve source schemas and live validation."""

import importlib.util
import unittest

import numpy as np

from aks import Buffer, TensorType, jit


def identity(x):
    return x


def buffers(pair: Buffer):
    return pair[0]


class NumpyBindingMetadataTests(unittest.TestCase):
    def test_native_aliases_metadata_and_layouts_keep_canonical_schema(self):
        with jit(identity) as function:
            for name, code in [('bool', 'bool'), ('i1', 'i8'), ('u1', 'u8'),
                               ('i4', 'i32'), ('f2', 'f16'), ('f4', 'f32'), ('f8', 'f64')]:
                for dtype in (np.dtype(name), np.dtype(name).newbyteorder('='),
                              np.dtype(name, metadata={'source': 'test'})):
                    base = np.ones((3, 7), dtype=dtype)
                    for array in (base, base[:, ::-1], base.T, base[:0], base[0, :1].reshape(())):
                        with self.subTest(dtype=dtype, shape=array.shape, strides=array.strides):
                            eager, arrays, schema = function._bind((array,), {})
                            self.assertEqual(schema, (('x', ('tensor', dtype.name, array.shape)),))
                            self.assertIs(arrays['_aks_arg_0'], array)
                            self.assertEqual(eager.arguments['x'].dtype.value, code)
                            deferred, _, deferred_schema = function._bind_for_compile((array,), {})
                            self.assertEqual(deferred_schema, schema)
                            self.assertEqual(deferred.materialize().arguments['x'].dtype.value, code)
                            _, _, compiled_schema = function._bind((array,), {}, trace=False)
                            self.assertEqual(compiled_schema, schema)
                            _, _, offline_schema = function._bind((TensorType(array.shape, code),), {}, type_specs=True)
                            self.assertEqual(offline_schema, schema)

    def test_nested_buffer_inputs_validate_every_dtype(self):
        with jit(buffers) as function:
            a, b = np.ones((3, 7), 'f4'), np.zeros((3, 7), 'i4')
            for trace in (True, False):
                _, arrays, schema = function._bind(([a, (b, a)],), {}, trace=trace)
                self.assertEqual(schema, (('pair', ('list', (
                    ('buffer', 'float32', (3, 7)), ('tuple', (
                        ('buffer', 'int32', (3, 7)), ('buffer', 'float32', (3, 7))))))),))
                self.assertEqual(len(arrays), 3)
                self.assertIs(arrays['_aks_arg_2'], a)
                for dtype in ('i2', 'i8', 'u4', 'c8', 'O', 'S2', 'M8[ns]',
                              np.dtype([('field', 'f4')]), np.dtype('f4').newbyteorder('S')):
                    with self.subTest(dtype=dtype), self.assertRaisesRegex(TypeError, 'unsupported JIT array dtype'):
                        function._bind(([a, (np.zeros((3, 7), dtype), a)],), {}, trace=trace)

    def test_changing_array_dtype_changes_schema_on_next_binding(self):
        with jit(identity) as function:
            array = np.ones((3, 7), 'f4')
            _, _, before = function._bind((array,), {}, trace=False)
            array.dtype = 'i4'
            _, _, after = function._bind((array,), {}, trace=False)
            self.assertNotEqual(before, after)
            self.assertEqual(after, (('x', ('tensor', 'int32', (3, 7))),))
            array.dtype = np.dtype('i4').newbyteorder('S')
            with self.assertRaisesRegex(TypeError, 'dtype'):
                function._bind((array,), {}, trace=False)

    @unittest.skipUnless(importlib.util.find_spec('ml_dtypes'), 'optional BF16 dependency')
    def test_optional_bfloat16_schema_matches_offline_type(self):
        from aks import bfloat16_dtype
        with jit(identity) as function:
            array = np.zeros((3, 7), bfloat16_dtype())[:, ::-1]
            eager, _, schema = function._bind((array,), {})
            deferred, _, actual = function._bind_for_compile((array,), {})
            _, _, offline = function._bind((TensorType(array.shape, 'bf16'),), {}, type_specs=True)
            self.assertEqual(schema, offline)
            self.assertEqual(actual, offline)
            self.assertEqual(eager.arguments['x'].dtype.value, 'bf16')
            self.assertEqual(deferred.materialize().arguments['x'].dtype.value, 'bf16')


if __name__ == '__main__':
    unittest.main()
