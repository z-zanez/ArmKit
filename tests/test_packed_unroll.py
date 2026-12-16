from dataclasses import replace
import importlib.util
import operator
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from aks import Schedule, bfloat16_dtype
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.lowering import Instruction, Value
from tests.test_packed_traversal import make_kernel, schedule_for, target


def matrix_trace(program):
    """Execute scalar address/control IR, recording each ordered matrix input."""
    values, trace = {}, []
    binary = dict(add=operator.add, sub=operator.sub, mul=operator.mul,
                  idiv=operator.floordiv, rem=operator.mod, lt=operator.lt,
                  eq=operator.eq, and_=operator.and_)

    def value(v):
        return values[v.name] if isinstance(v, Value) else v

    def visit(body):
        for ins in body:
            op = ins.op
            if op == 'for':
                for i in range(value(ins.attrs['extent'])):
                    values[ins.attrs['iv'].name] = i
                    visit(ins.body)
            elif op == 'if':
                if value(ins.args[0]):
                    visit(ins.body)
            elif op == 'arm_za_zero':
                trace.append(('zero',))
            elif op.startswith('arm_mopa_'):
                trace.append((ins.attrs['tile'], value(ins.args[2]), value(ins.args[3])))
            elif ins.result is not None:
                args = [value(arg) for arg in ins.args]
                if op == 'constant': result = ins.attrs['value']
                elif op in binary: result = binary[op](*args)
                elif op == 'select': result = args[1] if args[0] else args[2]
                elif op in ('arm_load_i8', 'arm_load_f16', 'arm_load_bf16'):
                    result = args[1]
                    if not 0 <= result < program.workspace_bytes:
                        raise AssertionError('packed load is outside the workspace')
                elif op.startswith('arm_'): result = 0
                else: raise AssertionError('unhandled scalar instruction: ' + op)
                values[ins.result.name] = result
    visit(program.body)
    return trace


def canonical_setup(body):
    names = {}

    def normalize(item):
        if isinstance(item, Value):
            return (names.setdefault(item.name, len(names)), item.dtype)
        if isinstance(item, Instruction):
            return (item.op, normalize(item.result), normalize(item.args),
                    normalize(item.attrs), normalize(item.body))
        if isinstance(item, dict):
            return {key: normalize(value) for key, value in item.items()}
        if isinstance(item, (tuple, list)):
            return tuple(normalize(value) for value in item)
        return item
    return normalize(body)


class PackedUnrollTests(unittest.TestCase):
    def test_composed_tuning_axis(self):
        from aks import packed_gemm_candidates, schedule_candidates
        for dtype in ('i8', 'f16', 'bf16'):
            base = packed_gemm_candidates(target(), dtype, za_tiles=(2,),
                **({'bf16_mode': 'sme-standard'} if dtype == 'bf16' else {}))
            configs = schedule_candidates(base, axes={'reduction_unroll': (1, 2, 4, 8)})
            self.assertEqual([config.schedule.reduction_unroll for config in configs], [1, 2, 4, 8])
            for config in configs:
                lower_sme(make_kernel(17, 33, 35, dtype), config.schedule, target())

    def test_schedule_contract(self):
        self.assertNotIn('reduction_unroll', Schedule().to_dict())
        for factor in (2, 4, 8):
            schedule = Schedule(matrix_engine='sme', reduction_unroll=factor, threads=2)
            self.assertEqual(Schedule(**schedule.to_dict()), schedule)
            self.assertEqual(schedule.child_schedule().reduction_unroll, factor)
        for factor in (True, False, 0, -1, 3, 16, 2.0, '2'):
            with self.assertRaises(ValueError): Schedule(matrix_engine='sme', reduction_unroll=factor)
        for engine in ('scalar', 'sve'):
            with self.assertRaisesRegex(ValueError, 'requires SME'):
                Schedule(matrix_engine=engine, reduction_unroll=2)

    def test_unsupported_operations_and_k_block(self):
        schedule = replace(schedule_for('i8'), reduction_unroll=2)
        for kernel in (make_kernel(17, 33, 9, 'i8', grouped=True),):
            with self.assertRaisesRegex(NotImplementedError, 'reduction_unroll requires'):
                lower_sme(kernel, schedule, target())
        with self.assertRaisesRegex(ValueError, 'must divide'):
            lower_sme(make_kernel(17, 33, 9, 'i8'), replace(schedule, tile=(16, 64, 12)), target())

    def test_ordered_addresses_and_unchanged_packing(self):
        for bits in (128, 512, 2048):
            lanes = bits // 32
            for dtype in ('i8', 'f16', 'bf16'):
                for k in (0, 1, 3, 9, 31, 32, 33, 65):
                    kernel = make_kernel(lanes + 1, lanes * 2 + 1, k, dtype)
                    for order in ('row-major', 'column-major'):
                        schedule = replace(schedule_for(dtype, 4, lanes), tile_order=order)
                        reference = lower_sme(kernel, schedule, target(bits))
                        expected = matrix_trace(reference)
                        for factor in (2, 4, 8):
                            candidate = lower_sme(kernel, replace(schedule, reduction_unroll=factor), target(bits))
                            self.assertEqual(matrix_trace(candidate), expected)
                            self.assertEqual(candidate.workspace_bytes, reference.workspace_bytes)
                            # Variable IDs in the setup follow body construction.
                            self.assertEqual(canonical_setup(candidate.setup), canonical_setup(reference.setup))

    def test_emitters_and_empty_outputs(self):
        for dtype in ('i8', 'f16', 'bf16'):
            schedule = replace(schedule_for(dtype), reduction_unroll=4)
            for shape in ((17, 65, 35), (0, 65, 35), (17, 0, 35)):
                program = lower_sme(make_kernel(*shape, dtype), schedule, target())
                for emitter in (ArmCEmitter, ArmLLVMEmitter):
                    source = emitter().emit(program)
                    self.assertNotIn('cblas', source)
                if 0 in shape[:2]:
                    self.assertEqual(program.workspace_bytes, 0)
                    self.assertEqual(program.body, [])


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1' and importlib.util.find_spec('ml_dtypes'),
                     'requires scheduled SME and BF16 provider')
class PackedUnrollNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aks import Target
        from aks.runtime import Compiler
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(os.environ.get('AKS_TEST_ARTIFACTS', cls.temp.name)) / 'packed-unroll'
        cls.compiler = Compiler(cache_dir=cls.root)
        cls.lanes = Target.host().sme_bits // 32

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def check(self, shape, dtype, *, raw=False, strided=False, epilogue=False):
        from tests.test_bfloat16_sme import reference as bf_reference
        rng = np.random.default_rng(92841)
        m, n, k = shape
        storage = {'i8': np.int8, 'f16': np.float16, 'bf16': bfloat16_dtype()}[dtype]
        values = {name: rng.integers(-4, 5, dims).astype(storage)
                  for name, dims in (('a', (m, k)), ('b', (k, n)))}
        if raw:
            values = {name: rng.integers(0, 65536, v.shape, dtype='u2').view(storage)
                      for name, v in values.items()}
        if strided:
            values = {name: v.T.copy().T[:, ::-1] for name, v in values.items()}
        if epilogue: values['bias'] = rng.integers(-2, 3, n).astype('f4')
        kernel = make_kernel(*shape, dtype, epilogue=epilogue)
        expected = bf_reference(values['a'], values['b']) if raw else kernel.interpret(**values)[0]
        original = {name: v.tobytes() for name, v in values.items()}
        for backend in ('llvm', 'c'):
            for order in ('row-major', 'column-major'):
                packing = None
                for factor in (1, 2, 4, 8):
                    schedule = replace(schedule_for(dtype, 4, self.lanes), tile_order=order,
                                       reduction_unroll=factor)
                    exe = self.compiler.build(kernel, schedule=schedule, backend=backend)
                    workspace = np.full(exe.workspace_bytes + 128, 165, 'u1')
                    output_type = 'i4' if dtype == 'i8' and not epilogue else 'f4'
                    owner = np.full(m * n + 32, 12345, output_type)
                    out = owner[16:-16].reshape(m, n)
                    exe(**values, outputs=(out,), workspace=workspace[64:-64])
                    np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))
                    np.testing.assert_array_equal(workspace[:64], 165)
                    np.testing.assert_array_equal(workspace[-64:], 165)
                    np.testing.assert_array_equal(owner[:16], 12345)
                    np.testing.assert_array_equal(owner[-16:], 12345)
                    if packing is not None:
                        np.testing.assert_array_equal(workspace[64:-64], packing)
                    packing = workspace[64:-64].copy()
                    self.assertEqual({name: v.tobytes() for name, v in values.items()}, original)

    def test_ordered_bfloat_special_values(self):
        self.check((3, 5, 35), 'bf16', raw=True)

    def test_types_tails_and_epilogues(self):
        for dtype in ('i8', 'f16', 'bf16'):
            self.check((17, 65, 35), dtype, strided=True, epilogue=True)
            self.check((16, 64, 64), dtype)

    def test_empty_and_tiny(self):
        for dtype in ('i8', 'f16', 'bf16'):
            for shape in ((1, 1, 1), (17, 33, 0), (0, 33, 3), (17, 0, 3)):
                self.check(shape, dtype)


if __name__ == '__main__': unittest.main()
