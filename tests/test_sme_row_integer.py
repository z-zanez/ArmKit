"""Exact integer masks in generic matrix/reduction regions."""

import importlib.util
import os
import unittest

import numpy as np

from aks import Kernel, Schedule, input_tensor, select
from aks.arm import lower_sme
from aks.arm_codegen import ArmCEmitter, ArmLLVMEmitter
from aks.ir import as_tensor
from test_sme_row import TARGET, operations


def masked_product(m=5, n=19):
    a, b = input_tensor('a', (m, 3)), input_tensor('b', (3, n))
    rows = input_tensor('rows', (m, 1), 'i32')
    columns = input_tensor('columns', (n, 1), 'i32').T
    offset = input_tensor('offset', (), 'i32')
    # Includes wrapping arithmetic, integer select, broadcast and typed views.
    boundary = select(rows > as_tensor(0, 'i32'), rows + offset, rows - offset)
    transformed = columns * as_tensor(3, 'i32')
    mask = (boundary.broadcast_to((m, n)) > transformed) & ~(rows < columns)
    result = select(mask, a @ b, -7)
    return Kernel('integer_row_mask', (result, result.sum(1), result.max(1)))


def samples(m=5, n=19):
    values = np.array([16777216, 16777217, 16777218, 2147483647, -2147483648,
                       -1, 0, 1, -16777217], 'i4')
    return dict(a=np.ones((m, 3), 'f4')[:, ::-1], b=np.ones((3, n), 'f4')[:, ::-1],
                rows=np.resize(values, m)[:, None][::-1],
                columns=np.resize(values, n)[:, None][::-1], offset=np.array(1, 'i4'))


class IntegerRowTests(unittest.TestCase):
    def test_shared_typed_operations_and_llvm_verification(self):
        for n in (0, 1, 19, 33, 64):
            graph = masked_product(n=n)
            program = lower_sme(graph, Schedule(matrix_engine='sme', tile=(16, 64, 32),
                                                outline_tiles=True, output_layout='strided'), TARGET)
            ops = {i.op for i in operations(program.body)}
            if n:
                self.assertTrue({'arm_integer_lt', 'arm_integer_gt', 'arm_integer_add',
                                 'arm_integer_sub', 'arm_integer_mul', 'arm_integer_select'} <= ops)
            for emitter in (ArmCEmitter, ArmLLVMEmitter):
                code = emitter().emit(program)
                if emitter is ArmLLVMEmitter and importlib.util.find_spec('llvmlite'):
                    import llvmlite.binding as llvm
                    llvm.parse_assembly(code).verify()

    def test_unsupported_integer_operators_are_diagnosed(self):
        a, b = input_tensor('a', (5, 3)), input_tensor('b', (3, 19))
        indices = input_tensor('indices', (5, 19), 'i32')
        for value in (indices.sum(1, keepdims=True), indices.max(1, keepdims=True), indices.min(1, keepdims=True)):
            graph = Kernel('unsupported_integer', select(value > as_tensor(0, 'i32'), a @ b, 0).sum(1))
            with self.assertRaises(NotImplementedError):
                lower_sme(graph, Schedule(matrix_engine='sme'), TARGET)


@unittest.skipUnless(os.environ.get('AKS_SME_TESTS') == '1', 'requires scheduled SME execution')
class NativeIntegerRowTests(unittest.TestCase):
    def test_causal_threshold_above_float_integer_range(self):
        from examples.reference_attention.attention import _kernel
        from aks.runtime import Compiler
        compiler = Compiler()
        kernel = _kernel('score_normalize', 2, 2, 0, 1, 'f32', 1., False, True, True, True)
        values = dict(q=np.empty((2, 0), 'f4'), k=np.empty((2, 0), 'f4'),
                      rows=np.array([[16777216], [16777217]], 'i4'),
                      columns=np.array([[16777216, 16777217]], 'i4'), neg_inf=np.array(-np.inf, 'f4'))
        expected = (np.array([[1, 0], [1, 1]], 'f4'), np.zeros((2, 1), 'f4'),
                    np.array([[1], [2]], 'f4'), np.array([[0], [np.log(2)]], 'f4'))
        for backend in ('llvm', 'c'):
            executable = compiler.build(kernel, backend=backend, schedule=Schedule(matrix_engine='sme'))
            for actual, reference in zip(executable(**values), expected):
                np.testing.assert_allclose(actual, reference, rtol=2e-6, atol=2e-6)
            print('CAUSAL_INT32_EXACT_PASS', backend, flush=True)

    def test_boundary_indices_negative_strides_wrapping_and_replay(self):
        from aks.runtime import Compiler
        compiler = Compiler()
        for backend in ('llvm', 'c'):
            for n in (0, 1, 19, 33):
                graph, values = masked_product(n=n), samples(n=n)
                executable = compiler.build(graph, backend=backend,
                    schedule=Schedule(matrix_engine='sme', tile=(16, 64, 32),
                                      outline_tiles=True, output_layout='strided'))
                owners = [np.full(tuple(2*d+2 for d in node.shape), 12345, 'f4') for node in graph.outputs]
                outputs = tuple(owner[tuple(slice(1, -1, 2) for _ in node.shape)][..., ::-1]
                                for node, owner in zip(graph.outputs, owners))
                workspace = np.full(executable.workspace_bytes + 128, 165, 'u1')
                call = executable.prepare(**values, outputs=outputs, workspace=workspace[64:-64])
                for replay in range(2):
                    if replay: values['offset'][...] = 2147483647
                    boundary = np.where(values['rows'] > 0,
                                        np.add(values['rows'], values['offset'], dtype='i4'),
                                        np.subtract(values['rows'], values['offset'], dtype='i4'))
                    columns = values['columns'].T
                    mask = (boundary > np.multiply(columns, 3, dtype='i4')) & ~(values['rows'] < columns)
                    result = np.where(mask, 3, -7).astype('f4')
                    maximum = result.max(1) if n else np.full((5,), -np.inf, 'f4')
                    for actual, expected in zip(call(), (result, result.sum(1), maximum)):
                        np.testing.assert_array_equal(actual, expected)
                    for owner in owners:
                        np.testing.assert_array_equal(owner[::2], 12345)
                        np.testing.assert_array_equal(owner[-1], 12345)
                        if owner.ndim == 2:
                            np.testing.assert_array_equal(owner[:, ::2], 12345)
                            np.testing.assert_array_equal(owner[:, -1], 12345)
                    np.testing.assert_array_equal(workspace[:64], 165)
                    np.testing.assert_array_equal(workspace[-64:], 165)
                print('INTEGER_ROW_PASS', backend, n, flush=True)


if __name__ == '__main__': unittest.main()
