"""Stride-guard versions must keep reduction and conditional SSA independent."""
import unittest
from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sve
from aks.lowering import Instruction, Value, iter_values
from aks.sme_panel import clone_region


class Names:
    def __init__(self):
        self.counter = 0

    def value(self, dtype):
        self.counter += 1
        return Value('clone' + str(self.counter), dtype)


def walk(body):
    for ins in body:
        yield ins
        yield from walk(ins.body)


class OutputGuardCloneTests(unittest.TestCase):
    def test_nested_reduction_and_conditional_bindings(self):
        external = Value('external', 'f32')
        address = Value('address', 'i64')
        iv, acc, result = Value('iv', 'i64'), Value('acc', 'f32'), Value('sum', 'f32')
        choice, selected = Value('choice', 'bool'), Value('selected', 'f32')
        update = Value('update', 'f32')
        body = [Instruction('reduce', result=result, args=(external,),
            attrs={'iv': iv, 'acc': acc, 'extent': 7}, body=[
                Instruction('constant', result=choice, attrs={'value': True}),
                Instruction('if_values', args=(choice, acc, external),
                    attrs={'results': (selected,), 'then_count': 0}),
                Instruction('add', result=update, args=(selected, acc))]),
            Instruction('store', args=(address, result), attrs={'output': 0})]
        names = Names()
        first, second = clone_region(names, body), clone_region(names, body)
        def values(block):
            return {v for i in walk(block) for v in iter_values((i.result, i.args, i.attrs))}
        original = values(body) - {external, address}
        self.assertFalse(original & values(first))
        self.assertFalse(original & values(second))
        self.assertEqual(values(first) & values(second), {external, address})
        cloned = first[0]
        condition = cloned.body[1]
        self.assertEqual(condition.args[1], cloned.attrs['acc'])
        self.assertEqual(cloned.body[2].args[0], condition.attrs['results'][0])
        self.assertEqual(first[1].args[1], cloned.result)
        self.assertEqual(body[0].attrs['iv'], iv)

    def test_grouped_reductions_and_external_operands(self):
        external = Value('external', 'vf32')
        iv = Value('iv', 'i64')
        accs = tuple(Value('a'+str(i), 'vf32') for i in range(2))
        results = tuple(Value('r'+str(i), 'vf32') for i in range(2))
        body = [Instruction('reduce_group', args=(external, external),
            attrs={'iv': iv, 'extent': 5, 'accs': accs, 'results': results},
            body=[Instruction('add', result=Value('sum', 'vf32'), args=accs)])]
        cloned = clone_region(Names(), body)[0]
        self.assertEqual(cloned.args, (external, external))
        self.assertNotEqual(cloned.attrs['iv'], iv)
        self.assertTrue(set(results).isdisjoint(cloned.attrs['results']))
        self.assertEqual(cloned.body[0].args, cloned.attrs['accs'])


class OutputGuardSelectionTests(unittest.TestCase):
    def program(self, graph):
        return lower_sve(graph,
            Schedule(matrix_engine='sve', tile=(1, 16, 1), output_layout='strided'),
            Target('aarch64-linux-gnu', features=('sve',), sve_bits=512))

    def test_producer_reduction_has_guarded_fast_and_fallback_bodies(self):
        x = input_tensor('x', (7, 33))
        producer = x*x+1
        program = self.program(Kernel('producer', (producer, producer.sum(0, order='ordered'))))
        outer = [i for i in program.body if i.op == 'if']
        self.assertEqual(len(outer), 2)
        for branch in outer:
            self.assertTrue(any(i.op == 'reduce' for i in walk(branch.body)))
        self.assertFalse(any(i.op == 'arm_output_scatter_store' for i in walk(outer[0].body)))
        self.assertTrue(any(i.op == 'arm_output_scatter_store' for i in walk(outer[1].body)))

    def test_pointwise_and_reduction_without_producer_do_not_clone(self):
        x = input_tensor('x', (7, 33))
        for graph in (Kernel('pointwise', (x+1, x*2)), Kernel('reduction', x.sum(0, order='ordered'))):
            program = self.program(graph)
            # Nested per-store guards remain, but no whole-body alternatives.
            self.assertFalse(any(i.op == 'if' and any(j.op == 'reduce' for j in walk(i.body))
                                 for i in program.body))


if __name__ == '__main__':
    unittest.main()
