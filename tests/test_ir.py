import json
import unittest
import numpy as np

from aks import DType, Kernel, Schedule, Target, Tensor, TensorType, input_tensor, select


class TypeTests(unittest.TestCase):
    def test_shape_validation(self):
        for bad in [-1, 1.2, True, "a-b"]:
            with self.assertRaises(ValueError): TensorType((bad,))

    def test_target_capabilities_are_independent(self):
        Target("aarch64-linux-gnu", features=("sve",), sve_bits=512)
        with self.assertRaises(ValueError): Target("aarch64-linux-gnu", features=("sme2",))
        with self.assertRaises(ValueError): Target("aarch64-linux-gnu", sme_bits=512)
        with self.assertRaises(ValueError): Target("aarch64-linux-gnu").require("sme")

    def test_schedule_rejects_unimplemented_policy(self):
        with self.assertRaises(NotImplementedError): Schedule(threads=2).validate_scalar()
        with self.assertRaises(ValueError): Schedule(tile=(0, 1, 1))


class IRTests(unittest.TestCase):
    def setUp(self):
        self.a = input_tensor("a", ("M", "K"))
        self.b = input_tensor("b", ("K", "N"))
        self.arrays = {"a": np.arange(12, dtype=np.float32).reshape(3, 4),
                       "b": np.arange(20, dtype=np.float32).reshape(4, 5)}

    def test_matmul_epilogue(self):
        kernel = Kernel("gemm_relu", (self.a @ self.b - 100).relu())
        np.testing.assert_array_equal(kernel.interpret(**self.arrays)[0],
                                      np.maximum(self.arrays["a"] @ self.arrays["b"] - 100, 0))

    def test_reduce_broadcast(self):
        a = input_tensor("a", ("M", "K"))
        k = Kernel("normalize", a / (a.sum(-1, True) + 1))
        x = self.arrays["a"]
        np.testing.assert_allclose(k.interpret(a=x)[0], x / (x.sum(-1, keepdims=True) + 1))

    def test_transpose_strided(self):
        a = input_tensor("a", (3, 2))
        x = self.arrays["a"][:, ::2]
        np.testing.assert_array_equal(Kernel("t", a.T).interpret(a=x)[0], x.T)

    def test_roundtrip(self):
        k = Kernel("fused", (self.a @ self.b).sum(1, True).sqrt())
        restored = Kernel.from_json(k.to_json())
        self.assertEqual(k.digest, restored.digest)
        np.testing.assert_array_equal(k.interpret(**self.arrays)[0], restored.interpret(**self.arrays)[0])

    def test_roundtrip_transpose(self):
        k = Kernel("t", self.a.T)
        self.assertEqual(k.to_json(), Kernel.from_json(k.to_json()).to_json())

    def test_int8_accumulator(self):
        a, b = input_tensor("a", (3, 4), "i8"), input_tensor("b", (4, 2), "i8")
        x, y = np.full((3, 4), 127, np.int8), np.full((4, 2), 127, np.int8)
        k = Kernel("int_gemm", a @ b)
        self.assertEqual(k.outputs[0].dtype, DType.I32)
        np.testing.assert_array_equal(k.interpret(a=x, b=y)[0], np.full((3, 2), 64516, np.int32))

    def test_empty_reduction(self):
        a = input_tensor("a", (2, 0))
        np.testing.assert_array_equal(Kernel("sum", a.sum(1)).interpret(a=np.zeros((2, 0), np.float32))[0], [0, 0])

    def test_empty_broadcast(self):
        a = input_tensor("a", (0, 2))
        self.assertEqual((a + 1).shape, (0, 2))

    def test_reject_mixed_dtype(self):
        with self.assertRaises(TypeError): self.a + self.a.cast("f64")

    def test_reject_python_branch(self):
        with self.assertRaises(TypeError): bool(self.a > 0)

    def test_reject_bad_shape(self):
        with self.assertRaises(ValueError): self.a @ input_tensor("x", (7, 4))
        with self.assertRaises(ValueError): self.a + input_tensor("x", (5,))

    def test_binding_rejects(self):
        k = Kernel("mm", self.a @ self.b)
        with self.assertRaises(ValueError): k.interpret(a=self.arrays["a"])
        with self.assertRaises(TypeError): k.interpret(a=self.arrays["a"].astype(np.float64), b=self.arrays["b"])
        with self.assertRaises(ValueError): k.interpret(a=self.arrays["a"], b=self.arrays["b"][:3])

    def test_duplicate_inputs(self):
        with self.assertRaises(ValueError): Kernel("bad", input_tensor("x", (2,)) + input_tensor("x", (2,)))

    def test_verify_forged_type(self):
        bad = Tensor("add", TensorType((1,), "f64"), (self.a, self.a))
        with self.assertRaises(ValueError): Kernel("bad", bad)

    def test_reject_serialized_forward_reference(self):
        data = Kernel("x", self.a + 1).to_dict()
        data["nodes"][0]["args"] = [99]
        with self.assertRaises(ValueError): Kernel.from_json(json.dumps(data))

    def test_reject_serialized_wrong_type(self):
        data = Kernel("x", self.a + 1).to_dict()
        data["nodes"][-1]["type"]["dtype"] = "f64"
        with self.assertRaises(ValueError): Kernel.from_json(json.dumps(data))

    def test_multi_output_ownership(self):
        k = Kernel("x", (self.a, self.a.T))
        x, y = k.interpret(a=self.arrays["a"])
        self.assertFalse(np.shares_memory(x, y))
        self.assertFalse(np.shares_memory(x, self.arrays["a"]))

    def test_select(self):
        k = Kernel("x", select(self.a > 5, self.a, -self.a))
        x = self.arrays["a"]
        np.testing.assert_array_equal(k.interpret(a=x)[0], np.where(x > 5, x, -x))

    def test_constants_reject_overflow(self):
        with self.assertRaises(ValueError): input_tensor("x", (2,), "i8") + 128
        with self.assertRaises(ValueError): self.a + float("inf")


if __name__ == "__main__":
    unittest.main()
