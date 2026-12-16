"""Coordinate-preserving output layout lowering and fallback address recovery."""
import unittest
import os
from pathlib import Path
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor
from aks.lowering import Instruction
from aks.output_layout import lower_output_views
from aks.sve_reduction import SVEReductionLowerer


def operations(body):
    for ins in body:
        yield ins
        yield from operations(ins.body)


class OutputCoordinatesTests(unittest.TestCase):
    def lower_store(self, *, known, mismatch=False):
        x = input_tensor('x', (3, 7, 19))
        lowerer = SVEReductionLowerer(Kernel('coordinates', x + 1),
            Schedule(matrix_engine='sve', tile=(1, 16, 1), output_layout='strided'),
            Target('aarch64-linux-gnu', features=('sve',), sve_bits=512))
        prefix = []
        indices = tuple(lowerer.const(prefix, index) for index in (1, 2, 16))
        address = lowerer.output_offset((3, 7, 19), indices, prefix)
        if not known:
            address = lowerer.binary(prefix, 'add', address, lowerer.const(prefix, 0))
        if mismatch:
            lowerer.output_coordinate_cache[address] = ((21, 19), indices)
        pg = lowerer.emit(prefix, 'arm_predicate', 'vpred', lowerer.const(prefix, 3))
        value = lowerer.emit(prefix, 'arm_splat', 'vf32', lowerer.const(prefix, 2., 'f32'))
        return lower_output_views(lowerer, [Instruction('arm_store',
            args=(pg, address, value), attrs={'output': 0})])

    def test_proven_coordinates_avoid_round_trip_division(self):
        body = list(operations(self.lower_store(known=True)))
        self.assertFalse(any(ins.op in {'rem', 'idiv'} for ins in body))
        self.assertTrue(any(ins.op == 'arm_output_scatter_store' for ins in body))

    def test_unknown_or_different_shape_uses_general_coordinates(self):
        for known, mismatch in ((False, False), (True, True)):
            body = list(operations(self.lower_store(known=known, mismatch=mismatch)))
            self.assertEqual(sum(ins.op == 'rem' for ins in body), 3)
            self.assertEqual(sum(ins.op == 'idiv' for ins in body), 3)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativeOutputCoordinatesTests(unittest.TestCase):
    def test_grouped_vectors_tails_and_transposed_inputs(self):
        from aks.runtime import Compiler
        from test_output_layout import destination
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'coordinate-groups')
        x = input_tensor('x', (3, 5, 129))
        shared = (x*x + 1).sqrt()
        graph = Kernel('grouped_coordinates', (shared+x, shared-x))
        base = np.arange(3*5*129, dtype='float32').reshape(3, 5, 129)/128
        for backend in ('c', 'llvm'):
            exe = compiler.build(graph, backend=backend,
                schedule=Schedule(matrix_engine='sve', tile=(1, 64, 1), output_layout='strided'))
            for data in (base, base[..., ::-1], np.ascontiguousarray(base.transpose(2, 1, 0)).transpose(2, 1, 0)):
                before = data.copy()
                wanted = graph.interpret(x=data)
                for mode in ('plain', 'transpose', 'reverse', 'padded'):
                    allocations = [destination(data.shape, 'f4', mode) for _ in wanted]
                    call = exe.prepare(x=data, outputs=[item[1] for item in allocations])
                    for _ in range(2):
                        call()
                        for (storage, output, touched), expected in zip(allocations, wanted):
                            np.testing.assert_array_equal(output.view('uint32'), expected.view('uint32'))
                            np.testing.assert_array_equal(storage[~touched], 93)
                        np.testing.assert_array_equal(data.view('uint32'), before.view('uint32'))
