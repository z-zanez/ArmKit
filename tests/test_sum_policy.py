"""Default reassociation, explicit order and serialized legacy compatibility."""
import os
from pathlib import Path
import unittest

from aks import Buffer, Kernel, input_tensor, kernel, load_block, store_block


def source(x: Buffer, out: Buffer, count, ordered=False):
    value = load_block(x, (0, 0), x.shape)
    for i in range(count):
        p = (value - value.max(1, keepdims=True)).exp()
        if ordered:
            value = p / p.sum(1, keepdims=True, order='ordered')
        else:
            value = p / p.sum(1, keepdims=True)
    store_block(out, (0, 0), value)


def source_moments(x, count):
    value = x
    for i in range(count):
        value = value * .5 + (value.sum(1, keepdims=True) + (value*value).sum(1, keepdims=True)) * .0001
    return value


class SumPolicyTests(unittest.TestCase):
    def test_mixed_order_group_keeps_vector_and_scalar_accumulators(self):
        from aks import Schedule
        from aks.arm import lower_sve
        from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
        from test_auto_schedule import TARGET
        from llvmlite import binding
        for length in (0, 1, 17, 129):
            x = input_tensor('x', (3, length))
            graph = Kernel('mixed_order', (x.sum(1), (x*x).sum(1),
                x.sum(1, order='ordered'), x.max(1)))
            program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(1, 64, 1)), TARGET)
            code = ArmCEmitter().emit(program)
            binding.parse_assembly(ArmLLVMEmitter().emit(program)).verify()
            if length:
                self.assertIn('svaddv_f32', code)
                self.assertIn('svadda_f32', code)

    def test_default_types_and_legacy_serialization(self):
        for dtype in ('f16', 'bf16', 'f32', 'f64', 'i8', 'u8', 'i32'):
            x = input_tensor('x', ('n',), dtype)
            default = Kernel('sum_policy', x.sum())
            ordered = Kernel('sum_policy', x.sum(order='ordered'))
            chosen = 'reassociated' if x.dtype.floating else 'ordered'
            explicit = Kernel('sum_policy', x.sum(order=chosen))
            self.assertEqual(default.digest, explicit.digest)
            self.assertEqual(Kernel.from_json(default.to_json()).digest, default.digest)
            # Missing order is the legacy serialized representation, not a
            # request to apply today's source-language default.
            self.assertNotIn('order', dict(ordered.outputs[0].attrs))
            restored = Kernel.from_json(ordered.to_json())
            self.assertEqual(restored.digest, ordered.digest)
            self.assertNotIn('order', dict(restored.specialize({'n': 17}).outputs[0].attrs))
            if x.dtype.floating: self.assertNotEqual(default.digest, ordered.digest)
            else: self.assertEqual(default.digest, ordered.digest)
        with self.assertRaises(ValueError): input_tensor('x', (17,)).sum(order='fast')

    def test_source_and_explicit_schedule_keep_semantics(self):
        from aks.source_memory import buffer_input
        from aks.arm import lower_sve
        from aks.arm_codegen import ArmLLVMEmitter
        from aks import Schedule
        from test_auto_schedule import TARGET
        from llvmlite import binding
        for ordered in (False, True):
            graph = kernel(source).trace(buffer_input('x', (17, 33)),
                buffer_input('out', (17, 33)), input_tensor('count', (), 'i32'), ordered=ordered)
            reductions = [n for n in graph.semantic_nodes if n.op == 'sum']
            self.assertTrue(reductions)
            self.assertTrue(all(dict(n.attrs).get('order', 'ordered') ==
                ('ordered' if ordered else 'reassociated') for n in reductions))
            program = lower_sve(graph, Schedule(matrix_engine='sve', tile=(1, 32, 1)), TARGET)
            binding.parse_assembly(ArmLLVMEmitter().emit(program)).verify()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'LX2 compute job required')
class NativeSumPolicyTests(unittest.TestCase):
    def test_shared_group_in_source_loop(self):
        import numpy as np
        from aks import jit
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'sum-loop')
        for backend in ('llvm', 'c'):
            for width in (17, 129, 4097):
                with jit(source_moments, compiler=compiler, backend=backend) as entry:
                    rng = np.random.default_rng(241067+width)
                    for steps in (0, 1, 3):
                        data = rng.normal(0,.2,(17,width)).astype('f4')
                        actual = entry(data, np.array(steps, 'i4'))
                        expected = data.astype('f8')
                        for _ in range(steps):
                            expected = expected*.5 + (expected.sum(1,keepdims=True)+(expected*expected).sum(1,keepdims=True))*.0001
                        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-7)

    def test_native_shared_groups_and_strict_member(self):
        import numpy as np
        from aks import Schedule
        from aks.runtime import Compiler
        from aks.testing import guarded_copy, guarded_empty
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'sum-groups')
        for backend in ('llvm', 'c'):
            for length in (0, 1, 17, 65, 129, 4097):
                x = input_tensor('x', (3, length))
                value = Kernel('mixed_order', (x.sum(1), (x*x).sum(1),
                    x.sum(1, order='ordered'), x.max(1)))
                exe = compiler.build(value, backend=backend,
                    schedule=Schedule(matrix_engine='sve', tile=(1, 64, 1)))
                data = guarded_copy(np.zeros((3, length), 'f4'))
                outputs = tuple(guarded_empty((3,), 'f4') for _ in value.outputs)
                work = guarded_empty((exe.workspace_bytes,), 'u1')
                call = exe.prepare(x=data.array, outputs=tuple(o.array for o in outputs), workspace=work.array)
                rng = np.random.default_rng(241063+length)
                for special in (False, True):
                    data.array[...] = rng.normal(0, .2, data.array.shape)
                    if special and length >= 17:
                        data.array[0] = np.resize(np.array([2**24, 1, -2**24, 1], 'f4'), length)
                        data.array[1, 0], data.array[2, 0] = np.nan, np.inf
                    with np.errstate(all='ignore'):
                        call()
                        ordered = np.zeros(3, 'f4')
                        for term in data.array.T: ordered = np.add(ordered, term, dtype='f4')
                        np.testing.assert_array_equal(outputs[2].array, ordered)
                        np.testing.assert_array_equal(outputs[3].array, data.array.max(1, initial=-np.inf))
                        for index, terms in ((0, data.array), (1, data.array*data.array)):
                            reference = terms.astype('f8').sum(1)
                            actual = outputs[index].array
                            finite = np.isfinite(reference)
                            bound = max(1, length) * np.finfo('f4').eps * np.abs(terms.astype('f8')).sum(1)
                            assert np.all(np.abs(actual[finite]-reference[finite]) <= bound[finite])
                            np.testing.assert_array_equal(np.isnan(actual), np.isnan(reference))
                            np.testing.assert_array_equal(np.isposinf(actual), np.isposinf(reference))
                    data.check()
                    work.check()
                    for output in outputs: output.check()

    def test_native_source_and_exported_strict_mode(self):
        from unittest.mock import patch
        import numpy as np
        from aks import jit, load_function
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'sum-policy'
        compiler = Compiler(cache_dir=root / 'cache')
        rng = np.random.default_rng(241062)
        for backend in ('llvm', 'c'):
            for ordered in (False, True):
                with jit(source, compiler=compiler, backend=backend) as entry:
                    data = rng.normal(0, .2, (17, 129)).astype('f4')
                    output, count = np.empty_like(data), np.array(3, 'i4')
                    with entry.prepare(data, output, count, ordered=ordered) as call:
                        for steps in (0, 1, 3):
                            data[...] = rng.normal(0, .2, data.shape)
                            count[...] = steps
                            call()
                            reference = data.astype('f8')
                            for _ in range(steps):
                                reference = np.exp(reference-reference.max(1, keepdims=True))
                                reference /= reference.sum(1, keepdims=True)
                            np.testing.assert_allclose(output, reference, rtol=3e-6, atol=2e-7)
                def reduce(x): return x.sum(order='ordered')
                with jit(reduce, compiler=compiler, backend=backend) as entry:
                    data = np.resize(np.array([2**24, 1, -2**24, 1], 'f4'), 257)
                    compiled = entry.compile(data)
                    expected = np.float32(0)
                    for term in data: expected = np.float32(expected + term)
                    bundle = compiled.export(root / ('strict-' + backend + '-' + str(ordered)))
                    with patch.object(Compiler, 'build', side_effect=AssertionError('recompile')):
                        with load_function(bundle) as loaded:
                            np.testing.assert_array_equal(loaded(data), expected)


if __name__ == '__main__': unittest.main()
