"""Different output extents must share only proven physical input addresses."""
import os
from itertools import product
from pathlib import Path
import unittest
import numpy as np
from aks import Kernel, Schedule, Target, input_tensor
from aks.sve_output_domains import plan
from aks.transforms import common_subexpressions


def graph(shapes=((3, 33), (4, 34)), count=4, dtype='f32', shifted=False, reverse=False):
    size = tuple(max(shape[axis] for shape in shapes)+2 for axis in range(len(shapes[0])))
    source = input_tensor('x', (count, *size), dtype)
    if reverse:
        source = source[(slice(None), *(slice(None) for _ in size[:-1]), slice(None, None, -1))]
    outputs = []
    for index, shape in enumerate(shapes):
        slices = tuple(slice(0, d) for d in shape)
        values = [source[(i, *slices)] for i in range(count)]
        value = values[0]*(index+1)
        for item in values[1:]:
            value = value+item
        neighbor = (*slices[:-1], slice(1, shape[-1]+1))
        value = value+source[(0, *neighbor)]
        if shifted and index:
            value = value+source[(0, *(slice(1, d+1) for d in shape))]
        outputs.append(value)
    return common_subexpressions(Kernel('output_domains', tuple(outputs)))


class OutputDomainTests(unittest.TestCase):
    def test_partition_covers_each_output_once(self):
        for shapes in (((3, 5), (4, 4)), ((2, 3, 5), (3, 4, 4), (3, 3, 6))):
            kernel = graph(shapes)
            domains = plan(kernel.outputs)
            self.assertIsNotNone(domains)
            for index, shape in enumerate(shapes):
                seen = []
                for cell in domains.cells:
                    if index in cell.outputs:
                        seen.extend(product(*(range(a, b) for a, b in zip(cell.lower, cell.upper))))
                self.assertEqual(len(seen), len(set(seen)))
                self.assertEqual(set(seen), set(product(*(range(d) for d in shape))))

    def test_different_shapes_share_addresses_not_nodes(self):
        kernel = graph()
        domains = plan(kernel.outputs)
        self.assertIsNotNone(domains)
        self.assertTrue(set(domains.reads[0].values()) & set(domains.reads[1].values()))
        self.assertFalse(set(domains.reads[0]) & set(domains.reads[1]))

    def test_vector_cells_cover_only_each_outputs_active_lanes(self):
        shapes = ((2, 17), (3, 18), (2, 33))
        domains = plan(graph(shapes).outputs, lanes=16)
        self.assertIsNotNone(domains)
        for cell in domains.cells:
            self.assertEqual(cell.lower[-1]%16, 0)
            self.assertEqual(cell.upper[-1]%16, 0)
            widths = [shapes[i][-1] for i in cell.outputs]
            self.assertEqual(widths, sorted(widths, reverse=True))
        for i, shape in enumerate(shapes):
            seen = []
            for cell in domains.cells:
                if i in cell.outputs:
                    seen.extend((row, col) for row in range(cell.lower[0], cell.upper[0])
                                for col in range(cell.lower[1], min(cell.upper[1], shape[1])))
            self.assertEqual(len(seen), len(set(seen)))
            self.assertEqual(set(seen), set(product(*(range(d) for d in shape))))

    def test_low_reuse_register_pressure_and_empty_domains_decline(self):
        for shapes, count in ((((3, 33), (3, 33)), 4), (((3, 33), (4, 34)), 2),
                              (((3, 33), (4, 34)), 9), (((0, 33), (4, 34)), 4),
                              (((2, 2), (80, 80)), 4)):
            self.assertIsNone(plan(graph(shapes, count).outputs))

    def test_ambiguous_projection_is_not_shared(self):
        x = input_tensor('x', (5, 5))
        others = [input_tensor('q'+str(i), (6, 6)) for i in range(4)]
        a, b = x+x.transpose(1, 0), x[:4, :]
        for item in others:
            a, b = a+item[:5, :5], b+item[:4, :5]
        domains = plan(Kernel('ambiguous_projection', (a, b)).outputs)
        self.assertIsNotNone(domains)
        self.assertNotIn(x, domains.reads[0])

    def test_effects_and_mismatched_ranks_decline(self):
        x = input_tensor('x', (3, 33))
        self.assertIsNone(plan((x, x.sum(0))))
        self.assertIsNone(plan((x, x[:, :32].sum(0))))


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativeOutputDomainTests(unittest.TestCase):
    def test_logical_negative_strides_and_integer_narrowing(self):
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'domain-reversed')
        for dtype, storage in (('f32', 'f4'), ('i8', 'i1')):
            kernel = graph(((33,), (34,)), dtype=dtype, reverse=True)
            data = (np.arange(np.prod(kernel.inputs[0].shape))%9).astype(storage).reshape(kernel.inputs[0].shape)
            for backend in ('c', 'llvm'):
                planned = compiler.plan(kernel, backend=backend, target=Target.host())
                exe = compiler.build(kernel, backend=backend, schedule=Schedule(**planned['schedule']))
                actual = exe(x=data)
                for value, expected in zip(actual, kernel.interpret(x=data)):
                    np.testing.assert_array_equal(value, expected)

    def test_normal_planning_types_layouts_and_boundaries(self):
        from aks.runtime import Compiler
        from test_output_layout import destination
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'domains')
        for dtype, storage_type in (('f32', 'f4'), ('i32', 'i4'), ('f16', 'f2')):
            for shapes in (((3, 33), (4, 34)), ((2, 3, 129), (3, 4, 128), (3, 3, 130))):
                kernel = graph(shapes, dtype=dtype, shifted=True)
                raw = (np.arange(np.prod(kernel.inputs[0].shape))%19).astype(storage_type).reshape(kernel.inputs[0].shape)
                for backend in ('c', 'llvm'):
                    planned = compiler.plan(kernel, backend=backend, target=Target.host())
                    self.assertEqual(planned['schedule']['matrix_engine'], 'sve')
                    exe = compiler.build(kernel, backend=backend,
                        schedule=Schedule(**{**planned['schedule'], 'output_layout':'strided'}))
                    self.assertEqual(exe.workspace_bytes, 0)
                    transposed = np.ascontiguousarray(raw.swapaxes(-1, -2)).swapaxes(-1, -2)
                    for data in (raw, raw[..., ::-1], transposed):
                        before = data.copy()
                        expected = kernel.interpret(x=data)
                        for mode in ('plain', 'reverse', 'padded', 'transpose'):
                            allocations = [destination(shape, storage_type, mode) for shape in shapes]
                            call = exe.prepare(x=data, outputs=[item[1] for item in allocations])
                            for _ in range(2):
                                call()
                                for (storage, out, touched), want in zip(allocations, expected):
                                    np.testing.assert_array_equal(out, want)
                                    np.testing.assert_array_equal(storage[~touched], 93)
                                np.testing.assert_array_equal(data, before)

    def test_computed_transpose_does_not_reuse_wrong_coordinates(self):
        from aks.runtime import Compiler
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'domain-transpose')
        x = input_tensor('x', (17, 17))
        sources = [input_tensor('q'+str(i), (18, 18)) for i in range(4)]
        a, b = x+x.transpose(1, 0), x[:16, :]
        for item in sources:
            a, b = a+item[:17, :17], b+item[:16, :17]
        a, b = a+sources[0][:17, 1:18], b+sources[0][:16, 1:18]
        kernel = Kernel('domain_projection', (a, b))
        data = {node.attr('name'):np.arange(np.prod(node.shape), dtype='f4').reshape(node.shape)
                for node in kernel.inputs}
        for backend in ('c', 'llvm'):
            planned = compiler.plan(kernel, backend=backend, target=Target.host())
            from aks.sve_affine_reads import eligible
            self.assertTrue(eligible(kernel, Schedule(**planned['schedule'])))
            self.assertIsNotNone(plan(kernel.outputs))
            exe = compiler.build(kernel, backend=backend, schedule=Schedule(**planned['schedule']))
            actual = exe(**data)
            for value, expected in zip(actual, kernel.interpret(**data)):
                np.testing.assert_array_equal(value, expected)
