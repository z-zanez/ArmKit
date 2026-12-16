"""Read-only snapshot forwarding preserves checks before later writes."""
from contextlib import ExitStack, nullcontext
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from aks import Buffer, Schedule, arange, input_tensor, kernel, load, store, load_block, store_block
from aks.arm import lower_sve
from aks.arm_codegen import VectorCEmitter, VectorLLVMEmitter
from aks.atomic_memory import ATOMIC_BOUNDS_STATUS, _walk
from reference_forwarding_candidate import single_pass_reference_reads, candidate
from aks.source_memory import buffer_input
from test_atomic_memory import NATIVE, host_function
from test_auto_schedule import TARGET
from test_source_memory import invoke_program


@kernel
def copy_read(source, destination, origin, mask):
    value = load(source, origin + arange(mask.shape[-1]), mask=mask)
    return store(destination, arange(mask.shape[-1]), value, mask=mask)


@kernel
def transform_read(source, destination, origin, mask):
    value = load(source, origin + arange(mask.shape[-1]), mask=mask)
    return store(destination, arange(mask.shape[-1]), value * 2 + 1, mask=mask)


@kernel
def reduce_read(source, destination, origin, mask):
    value = load(source, origin + arange(mask.shape[-1]), mask=mask)
    return (value * 2 + 1).sum(1)


@kernel
def reused_read(source, destination, origin, mask):
    value = load(source, origin + arange(mask.shape[-1]), mask=mask)
    store(destination, arange(mask.shape[-1]), value, mask=mask)
    return value


@kernel
def mutated_read(source, destination, origin, mask):
    value = load(source, origin + arange(mask.shape[-1]), mask=mask)
    store(source, arange(mask.shape[-1]), value, mask=mask)
    return value


@kernel
def checked_sequence(source, destination, origin, mask):
    store(destination, 0, 7)
    value = load(source, origin + arange(mask.shape[-1]), mask=mask)
    return store(destination, arange(mask.shape[-1]), value, mask=mask)


@kernel
def repeated_destination(source, destination, origin, mask):
    value = load(source, origin + arange(mask.shape[-1]), mask=mask)
    return store(destination, 0, value)


@kernel
def boolean_fallback(source, destination, origin, mask):
    value = load(source, origin + arange(mask.shape[-1]), mask=mask, other=True)
    return store(destination, 0, value)


@kernel
def negative_stride(source, destination, origin, mask):
    value = load(source, origin - arange(mask.shape[-1]) * 3, mask=mask)
    return store(destination, arange(mask.shape[-1]), value, mask=mask)


@kernel
def wrapped_stride(source, destination, origin, mask):
    value = load(source, origin + arange(mask.shape[-1]) * 1073741824, mask=mask)
    return store(destination, arange(mask.shape[-1]), value, mask=mask)


def public_block(source: Buffer, destination: Buffer, origin):
    value = load_block(source, (0, origin), (3, 37))
    return store_block(destination, (0, 0), value * 2 + 1)


def graph(dtype='f32', width=37, view='root', function=copy_read):
    root = buffer_input('source', (5, width + 17), dtype)
    return function.trace(root.T if view == 'transpose' else root,
        buffer_input('destination', (5, width + 17), dtype),
        input_tensor('origin', (3, 1), 'i32'), input_tensor('mask', (3, width), 'bool'))


def program(value, *, old=False, bits=512):
    with nullcontext() if old else candidate():
        return lower_sve(value, Schedule(matrix_engine='sve', tile=(1, bits // 32, 1)),
                         replace(TARGET, sve_bits=bits))


def arrays(value, *, sparse=False, invalid=False):
    source = next(n for n in value.inputs if n.attr('name') == 'source')
    width = next(n.shape[-1] for n in value.inputs if n.attr('name') == 'mask')
    data = np.arange(np.prod(source.shape)).reshape(source.shape).astype(source.dtype.numpy_name)
    mask = np.ones((3, width), bool)
    if sparse:
        mask[:, ::3] = False
    origin = np.array([[0], [7], [19]], 'i4')
    if invalid:
        origin[2] = data.size - width + 1
    result = dict(source=data, origin=origin, mask=mask)
    if any(n.attr('name') == 'destination' for n in value.inputs):
        result['destination'] = np.full(source.shape, 3, source.dtype.numpy_name)
    return result


class ForwardingContracts(unittest.TestCase):
    def test_consumers_and_mutation_boundaries(self):
        for function in (copy_read, transform_read, reduce_read):
            self.assertEqual(len(single_pass_reference_reads(graph(function=function))), 1)
        for function in (reused_read, mutated_read):
            value = graph(function=function)
            self.assertFalse(single_pass_reference_reads(value))
            for emitter in (VectorCEmitter, VectorLLVMEmitter):
                self.assertEqual(emitter().emit(program(value, old=True)), emitter().emit(program(value)))

    def test_forwarding_removes_snapshot_and_compiles_both_emitters(self):
        from llvmlite import binding
        binding.initialize_all_targets()
        binding.initialize_all_asmprinters()
        machine = binding.Target.from_triple('aarch64-linux-gnu').create_target_machine(features='+sve')
        for dtype in ('f32', 'i32', 'i8', 'u8', 'bool', 'f16', 'bf16'):
            for view in ('root', 'transpose'):
                value = graph(dtype, view=view)
                for bits in (128, 256, 512):
                    old, new = program(value, old=True, bits=bits), program(value, bits=bits)
                    self.assertGreater(old.workspace_bytes, new.workspace_bytes)
                    self.assertEqual(new.workspace_bytes, 0)
                    instructions = list(_walk(new.body))
                    self.assertTrue(any(i.op == 'check' for i in instructions))
                    self.assertTrue(any(i.op == 'reference_vector_read' for i in instructions))
                    VectorCEmitter().emit(new)
                    module = binding.parse_assembly(VectorLLVMEmitter().emit(new))
                    module.verify()
                    self.assertTrue(machine.emit_object(module))

    def test_reduction_consumer_uses_forwarded_loads(self):
        value = graph(function=reduce_read)
        old, new = program(value, old=True), program(value)
        self.assertLess(new.workspace_bytes, old.workspace_bytes)
        self.assertTrue(any(i.op == 'reference_vector_read' for i in _walk(new.body)))

    def test_unproved_index_preflight_keeps_existing_snapshot(self):
        from test_sve_reference import graph as indirect_graph
        value = indirect_graph()
        for emitter in (VectorCEmitter, VectorLLVMEmitter):
            self.assertEqual(emitter().emit(program(value)), emitter().emit(program(value, old=True)))


class ForwardingExecution:
    def check(self, value, cases, expected_status=0):
        with ExitStack() as stack:
            programs = [program(value, old=old) for old in (True, False)]
            functions = [stack.enter_context(host_function(p, self.backend)) for p in programs]
            for p, function in zip(programs, functions):
                function.workspace_owner = np.empty((p.workspace_bytes + 7) // 8, 'f8')
            for data in cases:
                results = []
                for p, function in zip(programs, functions):
                    bound = {key: value.copy() for key, value in data.items()}
                    status, outputs = invoke_program(function, p.kernel, bound)
                    results.append((status, outputs, bound))
                self.assertEqual(results[0][0], expected_status)
                self.assertEqual(results[1][0], expected_status)
                for key in data:
                    np.testing.assert_array_equal(results[0][2][key].reshape(-1).view('u1'),
                                                  results[1][2][key].reshape(-1).view('u1'))
                if not expected_status:
                    for before, after in zip(results[0][1], results[1][1]):
                        np.testing.assert_array_equal(before.reshape(-1).view('u1'), after.reshape(-1).view('u1'))

    def test_typed_views_masks_payloads_and_tails(self):
        for dtype in ('f32', 'i32', 'i8', 'u8', 'bool', 'f16', 'bf16'):
            for width in (1, 17, 37):
                for view in ('root', 'transpose'):
                    value = graph(dtype, width, view)
                    cases = [arrays(value, sparse=sparse) for sparse in (False, True)]
                    if dtype in ('f16', 'bf16'):
                        for data in cases:
                            data['source'].view('u2').flat[:6] = [0, 1, 0x8000, 0x7c01, 0x7f81, 0xffff]
                    self.check(value, cases)

    def test_pointwise_and_reduction(self):
        for function in (transform_read, reduce_read):
            for dtype in ('f32', 'i32'):
                value = graph(dtype, function=function)
                self.check(value, [arrays(value, sparse=sparse) for sparse in (False, True)])

    def test_invalid_read_prevents_later_writes_but_keeps_prior_effects(self):
        for view in ('root', 'transpose'):
            value = graph('i32', view=view, function=checked_sequence)
            self.check(value, [arrays(value, invalid=True)], ATOMIC_BOUNDS_STATUS)
            data = arrays(value, invalid=True)
            data['mask'][2, -1] = False
            self.check(value, [data, arrays(value)])

    def test_ordered_scalar_consumer_and_boolean_padding(self):
        for dtype in ('f32', 'i32', 'i8', 'u8', 'bool', 'f16', 'bf16'):
            function = boolean_fallback if dtype == 'bool' else repeated_destination
            value = graph(dtype, width=3, view='transpose', function=function)
            self.assertLess(program(value).workspace_bytes, program(value, old=True).workspace_bytes)
            data = arrays(value)
            data['source'].fill(0)
            masked = {key: array.copy() for key, array in data.items()}
            masked['mask'][2, -1] = False
            self.check(value, [data, masked])

    def test_affine_row_bounds_negative_steps_wrap_and_masked_invalid(self):
        for function, start, step in ((negative_stride, 108, -3), (wrapped_stride, 3, 1073741824)):
            value = graph('i32', view='transpose', function=function)
            data = arrays(value)
            data['origin'].fill(start)
            indices = (start + np.arange(37, dtype='i8') * step + 2**31) % 2**32 - 2**31
            data['mask'][...] = (indices >= 0) & (indices < data['source'].size)
            self.check(value, [data])


@unittest.skipUnless(NATIVE, 'scheduled snapshot-forwarding execution required')
class ForwardingCTests(ForwardingExecution, unittest.TestCase):
    backend = 'c'


@unittest.skipUnless(NATIVE, 'scheduled snapshot-forwarding execution required')
class ForwardingLLVMTests(ForwardingExecution, unittest.TestCase):
    backend = 'llvm'


@unittest.skipUnless(NATIVE, 'scheduled snapshot-forwarding execution required')
class ForwardingWorkflow(unittest.TestCase):
    @candidate()
    def test_default_jit_prepared_replay_and_compiler_free_reload(self):
        from aks import jit, load_function
        from aks.runtime import Compiler
        root = Path(os.environ['AKS_TEST_ARTIFACTS']) / 'reference-forwarding-workflow'
        root.mkdir(parents=True, exist_ok=False)
        compiler = Compiler(cache_dir=root / 'cache')
        source = np.arange(5 * 54, dtype='f4').reshape(5, 54)
        destination = np.zeros_like(source)
        origin = np.array(2, 'i4')
        def check(call):
            destination.fill(0)
            call()
            np.testing.assert_array_equal(destination[:3, :37], source[:3, int(origin):int(origin) + 37] * 2 + 1)
        with jit(public_block, compiler=compiler, backend=os.environ['AKS_FORWARDING_BACKEND']) as fn:
            check(lambda: fn(source, destination, origin))
            with fn.prepare(source, destination, origin) as call:
                origin[...] = 7
                check(call)
                bundle = call.export(root / 'bundle')
        with patch.object(Compiler, 'build', side_effect=AssertionError('reload compiled')):
            with load_function(bundle) as fn:
                with fn.prepare(source, destination, origin) as call:
                    origin[...] = 1
                    check(call)
