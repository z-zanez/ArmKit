import json
import os
from pathlib import Path
import unittest

import numpy as np
from aks import Kernel, input_tensor
from aks.expression_work import expression_work
from read_demand_reference import read_demands, single_pass_views
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from single_pass_reads_candidate import enabled
from test_sve_axis_reduction import TARGET, SCHEDULE


def fixture(kind, shape):
    x = input_tensor('x', shape)
    if kind == 'pointwise':
        output = (x + .125) * (x + .25)
    elif kind == 'bias':
        output = (x + input_tensor('bias', (shape[-1],))) * (x + .25)
    elif kind == 'sliced':
        x = input_tensor('x', (shape[0]*2+1, shape[1]*2+1))
        output = ((x+.125)*(x+.25))[1::2, -2::-2]
    elif kind == 'reduction':
        output = ((x + .125) * (x + .25)).sum(-1)
    elif kind == 'vertical':
        output = ((x + .125) * (x + .25)).sum(0)
    elif kind == 'half':
        output = x.cast('f16').cast('f32') * .25
    elif kind == 'integer':
        output = (x * 8).cast('i8', rounding='nearest_even', saturate=True)
    elif kind == 'dependent':
        output = x / (x.sum(-1, True) + 1)
    elif kind == 'shared':
        output = ((x + .125) * (x + .25), x.sum(-1))
    else:
        raise ValueError(kind)
    return Kernel('single_read_' + kind, output)


class ReadDemandTests(unittest.TestCase):
    def test_layout_guarded_reductions_without_preparation_storage(self):
        from llvmlite import binding
        for dtype in ('f32', 'f16', 'bf16', 'i32', 'i8', 'u8'):
            for axis in (0, 1):
                x = input_tensor('x', (3, 7, 17), dtype)
                graph = Kernel('guarded_read', x.sum(axis))
                baseline = lower_sve(graph, SCHEDULE, TARGET)
                with enabled():
                    candidate = lower_sve(graph, SCHEDULE, TARGET)
                self.assertLess(candidate.workspace_bytes, baseline.workspace_bytes)
                VectorCEmitter().emit(candidate)
                binding.parse_assembly(VectorLLVMEmitter().emit(candidate)).verify()

    def test_typed_inputs_and_distinct_views(self):
        from aks.transforms import common_subexpressions
        from llvmlite import binding
        for dtype in ('f32', 'f16', 'bf16', 'i32', 'i8', 'u8', 'bool'):
            x = input_tensor('x', (7, 33), dtype)
            graph = common_subexpressions(Kernel('typed_read', x.cast('f32') + .25))
            self.assertEqual(len(single_pass_views(graph)), 1)
            with enabled():
                program = lower_sve(graph, SCHEDULE, TARGET)
            VectorCEmitter().emit(program)
            binding.parse_assembly(VectorLLVMEmitter().emit(program)).verify()
        x = input_tensor('x', (7, 33))
        graph = common_subexpressions(Kernel('distinct_views', x + x[:, ::-1]))
        self.assertEqual(len(single_pass_views(graph)), 2)
        graph = common_subexpressions(Kernel('broadcast_read', x[:1, :] + x))
        demands = read_demands(graph)
        self.assertEqual(sum(d.single_pass for d in demands), 1)
        self.assertTrue(any(not d.complete for d in demands))

    def test_leaf_frontier_counts_without_traversing_operands(self):
        x = input_tensor('x', (7,))
        view = x[::-1]
        work = expression_work(((view+view,),), leaves=(view,))
        self.assertEqual(work.evaluations[view], 1)
        self.assertEqual(work.evaluations[x], 0)

    def test_single_scan_shared_subexpressions_and_broadcast(self):
        from aks.transforms import common_subexpressions
        for kind in ('pointwise', 'bias', 'sliced', 'reduction', 'vertical', 'half', 'integer'):
            graph = common_subexpressions(fixture(kind, (7, 257)))
            views = single_pass_views(graph)
            self.assertEqual(len(views), 1, kind)
            self.assertEqual(next(d for d in read_demands(graph) if d.node in views).view.leaf.attr('name'), 'x')
        for kind in ('dependent', 'shared'):
            self.assertFalse(single_pass_views(common_subexpressions(fixture(kind, (7, 257)))))

    def test_coordinate_effect_and_symbolic_boundaries(self):
        from aks.assertions import after
        x = input_tensor('x', (7, 19))
        token = input_tensor('token', (), 'i32')
        for output in (after(token, x+1), (x+1).reshape(19,7), (x+1).T):
            self.assertFalse(read_demands(Kernel('boundary', output)))
        self.assertFalse(read_demands(Kernel('symbolic', input_tensor('s', ('M','N'))+1)))
        self.assertFalse(single_pass_views(Kernel('empty', input_tensor('e', (0,19))+1)))

    def test_emitters_and_workspace(self):
        from aks.transforms import common_subexpressions
        from llvmlite import binding
        for kind in ('pointwise', 'bias', 'sliced', 'reduction', 'vertical', 'half', 'integer', 'dependent', 'shared'):
            graph = common_subexpressions(fixture(kind, (7, 257)))
            baseline = lower_sve(graph, SCHEDULE, TARGET)
            with enabled(): candidate = lower_sve(graph, SCHEDULE, TARGET)
            self.assertLessEqual(candidate.workspace_bytes, baseline.workspace_bytes, kind)
            if kind not in ('dependent','shared'):
                self.assertLess(candidate.workspace_bytes, baseline.workspace_bytes, kind)
            else:
                self.assertEqual(VectorCEmitter().emit(candidate), VectorCEmitter().emit(baseline))
            VectorCEmitter().emit(candidate)
            binding.parse_assembly(VectorLLVMEmitter().emit(candidate)).verify()


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'scheduled Arm execution required')
class NativeReadDemandTests(unittest.TestCase):
    def test_guarded_reductions_and_exports(self):
        from aks import OperatorBundle, export_bundle
        from aks.runtime import Compiler
        from test_sve_axis_reduction import exact_equal
        compiler = Compiler()
        backend = os.environ.get('AKS_READ_BACKEND', 'c')
        records = []
        for dtype in ('f32', 'f16', 'bf16', 'i32', 'i8', 'u8'):
            for axis in (0, 1):
                x = input_tensor('x', (3, 7, 17), dtype)
                graph = Kernel('guarded_read', x.sum(axis))
                with enabled():
                    exe = compiler.build(graph, backend=backend, schedule=SCHEDULE)
                base = np.arange(357).reshape(x.shape).astype(x.dtype.numpy_name)
                for array in (base, np.asfortranarray(base), base[::-1, :, ::-1]):
                    scratch = np.full(exe.workspace_bytes+128, 165, 'u1')
                    guard = np.full(int(np.prod(graph.outputs[0].shape))+32, 93,
                                    dtype=graph.outputs[0].dtype.numpy_name)
                    output = guard[16:-16].reshape(graph.outputs[0].shape)
                    call = exe.native(compiler).prepare(x=array, outputs=(output,), workspace=scratch[64:-64])
                    call()
                    exact_equal(output, graph.interpret(x=array)[0])
                    np.testing.assert_array_equal(scratch[:64], 165)
                    np.testing.assert_array_equal(scratch[-64:], 165)
                    np.testing.assert_array_equal(guard[:16], 93)
                    np.testing.assert_array_equal(guard[-16:], 93)
                if dtype == 'f32':
                    path = Path(os.environ['AKS_TEST_ARTIFACTS'])/f'read-{backend}-{axis}'
                    export_bundle(exe, path)
                    loaded = OperatorBundle(path).load()
                    exact_equal(loaded(x=base)[0], graph.interpret(x=base)[0])
                records.append(dict(dtype=dtype, axis=axis, sha256=exe.metadata['library_sha256']))
        output = Path(os.environ['AKS_TEST_ARTIFACTS'])/'read-demand-guarded.json'
        output.write_text(json.dumps(dict(status='passed', records=records), indent=2)+'\n')

    def test_measured_binary_identities(self):
        from aks.runtime import Compiler
        compiler = Compiler()
        backend = os.environ.get('AKS_READ_BACKEND', 'c')
        records = json.loads(Path(os.environ['AKS_READ_EXPECTATIONS']).read_text())
        checked = []
        for row in records:
            if row['backend'] != backend:
                continue
            if row['kind'].startswith('typed_'):
                x = input_tensor('x', row['shape'], row['kind'][6:])
                graph = Kernel('typed_read', x.cast('f32')+.25)
            else:
                graph = fixture(row['kind'], row['shape'])
            with enabled():
                exe = compiler.build(graph, backend=backend, schedule=SCHEDULE)
            self.assertEqual(exe.metadata['library_sha256'], row['library_sha256'][1])
            self.assertEqual(exe.workspace_bytes, row['workspace_bytes'][1])
            checked.append(row)
        self.assertEqual(len(checked), 24)
        output = Path(os.environ['AKS_TEST_ARTIFACTS'])/'read-demand-identities.json'
        output.write_text(json.dumps(dict(status='passed', records=checked), indent=2)+'\n')


if __name__ == '__main__': unittest.main()
