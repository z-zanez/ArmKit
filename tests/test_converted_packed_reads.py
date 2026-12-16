"""Complete converted read views retain dtype, rounding and snapshot semantics."""
import unittest
from aks import Kernel, arange, for_loop, input_tensor
from aks.ir import as_tensor
from aks.packed_reads import read_layouts
from aks.source_memory import buffer_input, memory_operation


def read_graph():
    source = buffer_input('a', (17,33), 'f32')
    return memory_operation(as_tensor(0,'i32'), source, arange(561).reshape(17,33),
                            operation='read', mask=True)


def converted(read, dtype, rounding='nearest_even'):
    return read.cast(dtype, **(dict(rounding=rounding, saturate=True) if dtype == 'i8' else {}))


class ConvertedPackedReadsTests(unittest.TestCase):
    def test_complete_conversions_and_views(self):
        for dtype in ('f16','bf16','i8'):
            read = read_graph()
            value = converted(read, dtype).reshape(1,17,33).reshape(17,33).T
            graph = Kernel('converted', value @ input_tensor('b',(17,19),dtype))
            self.assertNotIn(read, read_layouts(graph.nodes, graph.outputs))
            choice = read_layouts(graph.nodes, graph.outputs, converted=True)[read]
            self.assertEqual(choice.value.dtype.value, dtype)
            self.assertEqual(choice.value.shape, (33,17))
            self.assertEqual(choice.operands, (value,))
            self.assertFalse(read_layouts(graph.nodes, graph.outputs, dtypes={'f32'}, converted=True))

    def test_escaping_or_conflicting_conversions_keep_snapshot(self):
        read = read_graph()
        f16 = converted(read,'f16')
        bf16 = converted(read,'bf16')
        nearest = converted(read,'i8','nearest_even')
        trunc = converted(read,'i8','trunc')
        half_weight = input_tensor('half_weight',(33,19),'f16')
        int_weight = input_tensor('int_weight',(33,19),'i8')
        cases = ((read, f16 @ half_weight), (read.sum(0), f16 @ half_weight),
                 (f16 @ half_weight, bf16 @ input_tensor('bfloat_weight',(33,19),'bf16')),
                 (nearest @ int_weight, trunc @ int_weight),
                 (f16[:1] @ half_weight,), (f16.cast('f32').cast('f16') @ half_weight,))
        for outputs in cases:
            graph = Kernel('conflict', outputs)
            self.assertNotIn(read, read_layouts(graph.nodes, graph.outputs, converted=True))

    def test_capture_before_and_after_conversion(self):
        for dtype in ('f16','bf16','i8'):
            for inside in (False, True):
                read = read_graph()
                weight = input_tensor('b',(33,19),dtype)
                saved = read if inside else converted(read,dtype)
                output = for_loop(input_tensor('count',(),'i32'), input_tensor('initial',(17,19),'f32'),
                    lambda i,total,a,b: total + ((converted(a,dtype) if inside else a) @ b).cast('f32'),
                    captures=(saved,weight))
                graph = Kernel('captured',output)
                choice = read_layouts(graph.nodes,graph.outputs,converted=True)[read]
                self.assertEqual(choice.value.dtype.value,dtype)
                self.assertTrue(choice.captures)
                escaped = Kernel('escaped',(output,read))
                self.assertNotIn(read,read_layouts(escaped.nodes,escaped.outputs,converted=True))


if __name__ == '__main__':
    unittest.main()
