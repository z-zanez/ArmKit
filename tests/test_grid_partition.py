import json
import unittest

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.partition import partition
from aks.runtime import Compiler
from aks.tensor_plan import binding_view
from test_preparation import matrix, TARGET


class GridPartitionTests(unittest.TestCase):
    def compare(self, graph, inputs, shape):
        schedule = Schedule(threads=4, task_shape=shape)
        plan = partition(graph, schedule)
        outputs = tuple(np.zeros(node.shape, node.dtype.numpy_name) for node in graph.outputs)
        coverage = np.zeros(graph.outputs[0].shape, 'i4')
        names = [n.attr('name') for n in graph.inputs]
        for task in plan.tasks:
            bound = task.bind(inputs)
            values = task.kernel.interpret(**bound)
            for out, value in zip(outputs, values): plan.output_view(out, task)[:] = value
            plan.output_view(coverage, task)[:] += 1
            for binding in task.bindings:
                view = binding_view(binding, names)
                source = inputs[names[view['root']]]
                item = bound[binding.name]
                offset = sum(a*b for a,b in zip(view['origin'], source.strides))
                strides = tuple(sum(a*b for a,b in zip(row, source.strides)) for row in view['strides'])
                self.assertEqual(tuple(view['shape']), item.shape)
                if item.size:
                    self.assertEqual(source.ctypes.data+offset, item.ctypes.data)
                    self.assertEqual(strides, item.strides)
                    self.assertTrue(np.shares_memory(item, source))
            if outputs[0].size:
                offset = plan.output_offset(outputs[0].shape, task)*outputs[0].itemsize
                self.assertEqual(plan.output_view(outputs[0], task).ctypes.data, outputs[0].ctypes.data+offset)
        np.testing.assert_array_equal(coverage, 1)
        for output, reference in zip(outputs, graph.interpret(**inputs)):
            np.testing.assert_array_equal(output, reference)
        self.assertEqual(json.loads(json.dumps(plan.to_dict())), plan.to_dict())
        return plan

    def test_schedule_validation_and_roundtrip(self):
        for args in ({'task_shape':(2,3)}, {'threads':2,'task_shape':(0,0)},
                     {'threads':'4','task_shape':(2,3)}, {'threads':True,'task_shape':(2,3)},
                     {'threads':2,'task_shape':(True,3)}, {'threads':2,'task_shape':(-1,3)},
                     {'threads':2,'task_shape':(2,3),'task_rows':4},
                     {'threads':2,'task_shape':(2,3),'task_axis':1}):
            with self.assertRaises(ValueError): Schedule(**args)
        schedule = Schedule(threads=4, task_shape=[16,32], shared_packing=True, matrix_engine='sme')
        self.assertEqual(Schedule(**schedule.to_dict()), schedule)
        child = schedule.child_schedule()
        self.assertEqual(child.task_shape, ())
        self.assertEqual(child.output_layout, 'strided')
        self.assertNotIn('task_shape', Schedule().to_dict())

    def test_matmul_epilogue_tail_and_transposed_views(self):
        a = input_tensor('a', (19,35))
        b = input_tensor('b', (49,19))
        bias = input_tensor('bias', (49,))
        graph = Kernel('grid_epilogue', (a.T @ b.T + bias).T)
        inputs = dict(a=np.arange(19*70,dtype='f4').reshape(19,70)[:,::-2] % 3,
                      b=np.ones((49,38),'f4')[:,::2], bias=np.arange(49,dtype='f4'))
        plan = self.compare(graph, inputs, (16,16))
        self.assertEqual(len(plan.tasks), 12)
        self.assertLessEqual(len({t.kernel.digest for t in plan.tasks}), 4)

    def test_three_dimensional_scan_and_multiple_outputs(self):
        x = input_tensor('x', (5,7,9))
        graph = Kernel('grid_scan', (x.cumsum(2), x*2+1))
        self.compare(graph, {'x':np.ones((5,7,9),'f4')}, (2,3,0))
        with self.assertRaises(NotImplementedError): partition(graph, Schedule(threads=4,task_shape=(2,3,4)))

    def test_reduction_with_broadcast(self):
        x = input_tensor('x', (5,7,9))
        y = x.sum(2)
        graph = Kernel('grid_reduction', (y, y*2+1))
        self.compare(graph, {'x':np.arange(5*7*9,dtype='f4').reshape(5,7,9)}, (2,3))

    def test_block_scale_alignment_and_tail(self):
        graph = matrix('i8', (35,49,19), block=(8,16,7))
        values = {node.attr('name'):np.ones(node.shape,node.dtype.numpy_name) for node in graph.inputs}
        self.compare(graph, values, (16,32))
        with self.assertRaises(ValueError): partition(graph, Schedule(threads=4,task_shape=(12,32)))
        with self.assertRaises(ValueError): partition(graph, Schedule(threads=4,task_shape=(16,24)))

    def test_zero_extent_and_invalid_output_shapes(self):
        for dims in ((0,19),(17,0)):
            x = input_tensor('x', dims)
            self.compare(Kernel('grid_empty', x+1), {'x':np.zeros(dims,'f4')}, (4,8))
        x = input_tensor('x', (7,9))
        with self.assertRaises(ValueError): partition(Kernel('rank',x), Schedule(threads=4,task_shape=(2,)))
        with self.assertRaises(NotImplementedError):
            partition(Kernel('shape',(x,x.sum(1,keepdims=True))),Schedule(threads=4,task_shape=(2,3)))

    def test_shared_preparation_reuses_both_operands(self):
        compiler = Compiler.__new__(Compiler)
        for dtype in ('f32','i8','f16','bf16'):
            graph = matrix(dtype,(35,49,19))
            schedule = Schedule(matrix_engine='sme', threads=4, task_shape=(16,16),
                shared_packing=True, bf16_mode='sme-standard' if dtype=='bf16' else 'strict')
            plan = compiler.inspect_preparation(graph, schedule=schedule, target=TARGET).to_dict()
            self.assertEqual(len(plan['partition']['tasks']),12)
            # FP32's one-column tail broadcasts B directly, without a producer.
            self.assertEqual(len(plan['preparations']),6 if dtype=='f32' else 7)
            self.assertTrue(all(group['shared'] for group in plan['preparations']))
            self.assertGreater(plan['deduplicated_storage_bytes'],0)


if __name__ == '__main__': unittest.main()
