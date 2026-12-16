import json
import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.codegen import CEmitter, LLVMEmitter
from aks.lowering import lower


def exact_integer(value, dtype, mode):
    bounds = np.iinfo(dtype)
    value = float(value)
    if math.isnan(value): return 0
    if value <= bounds.min: return int(bounds.min)
    if value >= bounds.max: return int(bounds.max)
    rounded = {"nearest_even": round, "trunc": math.trunc, "floor": math.floor, "ceil": math.ceil}[mode](value)
    return min(int(bounds.max), max(int(bounds.min), rounded))


def samples(dtype):
    values = [np.nan, np.inf, -np.inf, -0., 0., -300., -128.75, -128.5,
              -127.5, -126.5, -2.5, -1.5, -.5, .5, 1.5, 2.5, 126.5,
              127.5, 128.5, 254.5, 255.5, 256., -2147483649., -2147483648.,
              -2147483647.5, 2147483646.5, 2147483647., 2147483648., 1e20, -1e20]
    x = np.asarray(values, dtype=dtype)
    near = np.asarray([-128., 127., 255., -2147483648., 2147483648.], dtype=dtype)
    return np.concatenate([x, np.nextafter(near, np.array(-np.inf, dtype)),
                           np.nextafter(near, np.array(np.inf, dtype))])


class ConversionTests(unittest.TestCase):
    def test_explicit_contract_required(self):
        a = input_tensor("a", (3,))
        for options in ({}, {"rounding": "trunc"}, {"rounding": "nearest_even", "saturate": False},
                        {"rounding": "away", "saturate": True}):
            with self.assertRaises(ValueError): a.cast("i8", **options)
        with self.assertRaises(ValueError): a.cast("f64", rounding="trunc", saturate=True)

    def test_reference_rounding_and_special_values(self):
        for source in ("f32", "f64"):
            values = samples("float32" if source == "f32" else "float64")
            a = input_tensor("a", (values.size,), source)
            for dtype in ("i8", "u8", "i32"):
                for mode in ("nearest_even", "trunc", "floor", "ceil"):
                    kernel = Kernel("cast", a.cast(dtype, rounding=mode, saturate=True))
                    expected = [exact_integer(x, kernel.outputs[0].dtype.numpy_name, mode) for x in values]
                    np.testing.assert_array_equal(kernel.interpret(a=values)[0], expected)

    def test_serialized_policy_and_no_unsafe_mode(self):
        a = input_tensor("a", (3,))
        kernel = Kernel("policy", a.cast("i8", rounding="nearest_even", saturate=True))
        self.assertEqual(Kernel.from_json(kernel.to_json()).digest, kernel.digest)
        malformed = json.loads(kernel.to_json())
        malformed["nodes"][-1]["attrs"]["saturate"] = False
        with self.assertRaises(ValueError): Kernel.from_json(json.dumps(malformed))
        with self.assertRaises(NotImplementedError): lower(kernel, Schedule(math_mode="fast"))

    def test_two_independent_conversions(self):
        a = input_tensor("a", (3,))
        program = lower(Kernel("cast", a.cast("i8", rounding="nearest_even", saturate=True)))
        self.assertIn("aks_sat_integer", CEmitter().emit(program))
        ir = LLVMEmitter().emit(program)
        self.assertIn("llvm.roundeven.f32", ir)
        self.assertIn("llvm.fptosi.sat.i8.f32", ir)
        self.assertNotIn("aks_sat_integer", ir)


@unittest.skipUnless(os.environ.get("AKS_NATIVE_TESTS") == "1", "requires allocated native compiler")
class NativeConversionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks.runtime import Compiler
        cls.temporary = tempfile.TemporaryDirectory()
        retained = os.environ.get("AKS_TEST_ARTIFACTS")
        cls.compiler = Compiler(cache_dir=str(Path(retained) / "conversion") if retained else cls.temporary.name)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_all_policies_and_endpoints(self):
        for source in ("f32", "f64"):
            values = samples("float32" if source == "f32" else "float64")[::-1]
            a = input_tensor("a", (values.size,), source)
            outputs = tuple(a.cast(dtype, rounding=mode, saturate=True)
                            for dtype in ("i8", "u8", "i32") for mode in ("nearest_even", "trunc", "floor", "ceil"))
            kernel = Kernel("all_casts", (*outputs, a.cast("bool")))
            expected = kernel.interpret(a=values)
            for backend in ("c", "llvm"):
                executable = self.compiler.build(kernel, backend=backend)
                for actual, reference in zip(executable(a=values), expected):
                    np.testing.assert_array_equal(actual, reference)

    def test_quantize_dequantize_composition(self):
        a, scale = input_tensor("a", (7, 19)), input_tensor("scale", (7, 1))
        quantized = (a / scale).cast("i8", rounding="nearest_even", saturate=True)
        kernel = Kernel("qdq", (quantized, quantized.cast("f32") * scale))
        rng = np.random.default_rng(333)
        arrays = {"a": rng.normal(size=(7, 38)).astype(np.float32)[:, ::-2],
                  "scale": np.linspace(.01, .1, 7, dtype=np.float32).reshape(7, 1)}
        for backend in ("c", "llvm"):
            executable = self.compiler.build(kernel, backend=backend)
            for actual, expected in zip(executable(**arrays), kernel.interpret(**arrays)):
                np.testing.assert_array_equal(actual, expected)

    def test_empty_conversion(self):
        a = input_tensor("a", (0, 7))
        kernel = Kernel("empty_cast", a.cast("i32", rounding="trunc", saturate=True))
        for backend in ("c", "llvm"):
            executable = self.compiler.build(kernel, backend=backend)
            self.assertEqual(executable(a=np.zeros((0, 7), np.float32))[0].shape, (0, 7))
