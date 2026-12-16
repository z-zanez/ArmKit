"""Descriptor-guarded coalescing of pure FP32 pointwise axes."""
from dataclasses import replace
import math

from .arm import SVEElementwiseLowerer
from .guarded_program import guarded_program
from .ir import Kernel
from .types import TensorType
from .sve_reduction import SVEReductionLowerer


_ALLOWED = {'input', 'constant', 'add', 'sub', 'mul', 'div', 'fma', 'lt', 'le',
            'gt', 'ge', 'eq', 'ne', 'select', 'sqrt', 'abs', 'floor', 'ceil',
            'trunc', 'round_even', 'exp', 'log', 'tanh', 'sin', 'cos'}


def eligible(kernel, schedule):
    if (len(kernel.outputs) != 1 or schedule.output_layout != 'contiguous'
            or schedule.matrix_engine != 'sve' or schedule.regions
            or len(kernel.nodes) > 64):
        return False
    shape = kernel.outputs[0].shape
    if (len(shape) != 2 or any(type(n) is not int or n <= 1 for n in shape)
            or kernel.outputs[0].dtype.value != 'f32'):
        return False
    return (bool(kernel.inputs) and all(n.op in _ALLOWED and
        n.dtype.value in {'f32', 'bool'} and
        (n.shape == shape or math.prod(n.shape) == 1) and
        (n.op != 'input' or n.dtype.value == 'f32') for n in kernel.nodes))


class LinearLowerer(SVEElementwiseLowerer):
    def load_view(self, node, indices, varying_axis, predicate, body, *, direct_access=None):
        if node.op != 'input' or len(node.shape) != 1 or varying_axis != 0:
            raise AssertionError('linear branch requires descriptor-proved input coordinates')
        offset = self.binary(body, 'mul', indices[0], self.const(body, 4))
        words = self.emit(body, 'arm_source_words', 'vi32', predicate, offset,
                          input=self.inputs[node])
        return self.emit(body, 'arm_reinterpret_f32', 'vf32', words)


class GuardedLinearLowerer(SVEReductionLowerer):
    def load_view(self, node, indices, varying_axis, predicate, body, *, direct_access=None):
        if not node.shape:
            return super().load_view(node, indices, varying_axis, predicate, body,
                                     direct_access=True)
        return LinearLowerer.load_view(self, node, indices, varying_axis, predicate, body)


def coalesced_kernel(kernel, target):
    """Project the guarded contiguous branch's logical iteration space."""
    from .schedule import Schedule
    if not target.sve_bits or 'sve' not in target.features:
        return None
    if not eligible(kernel, Schedule(matrix_engine='sve')):
        return None
    translated = {}
    for node in kernel.nodes:
        size = math.prod(node.shape)
        shape = (size,) if size > 1 else ()
        translated[node] = replace(node, type=TensorType(shape, node.dtype),
                                   args=tuple(translated[arg] for arg in node.args))
    return Kernel(kernel.name, translated[kernel.outputs[0]])


def lower_linear_pointwise(lowerer, fallback, target):
    kernel, schedule = lowerer.kernel, lowerer.schedule
    if not eligible(kernel, schedule) or fallback.region_plan:
        return fallback
    from .sve_affine_reads import AffineReadLowerer
    from .select_math import branch_plans
    guarded = type(lowerer) is AffineReadLowerer and bool(branch_plans(kernel))
    if type(lowerer) is not SVEElementwiseLowerer and not guarded:
        return fallback
    original = SVEElementwiseLowerer(kernel, schedule, target)
    # Include the finalized fallback's alternate paths in its SSA namespace.
    def numbers(block):
        for ins in block:
            for value in (ins.result, ins.attrs.get('iv'), ins.attrs.get('acc'),
                          *ins.attrs.get('accs', ()), *ins.attrs.get('results', ())):
                if value is not None and value.name.startswith('v'):
                    yield int(value.name[1:])
            yield from numbers(ins.body)
    original.counter = max(numbers(fallback.setup + fallback.body), default=0)
    guard = []
    condition = original.const(guard, True, 'bool')
    for node in original.kernel.inputs:
        if math.prod(node.shape) == 1:
            continue
        expected = 1
        for axis in reversed(range(len(node.shape))):
            stride = original.emit(guard, 'stride', 'i64', slot=original.strides[node] + axis)
            equal = original.binary(guard, 'eq', stride, original.const(guard, expected), 'bool')
            condition = original.binary(guard, 'and', condition, equal, 'bool')
            expected *= node.shape[axis]
    opposite = original.emit(guard, 'logical_not', 'bool', condition)
    flat = coalesced_kernel(original.kernel, target)
    if flat is None:
        return fallback
    linear = (GuardedLinearLowerer if guarded else LinearLowerer)(flat, schedule, target)
    linear.counter = original.counter
    assert [n.attr('name') for n in linear.kernel.inputs] == [
        n.attr('name') for n in original.kernel.inputs]
    alternate = linear.lower()
    if alternate.workspace_bytes or alternate.setup or alternate.preparations:
        raise AssertionError('linear branch must not allocate or prepare inputs')
    alternate = replace(alternate, kernel=fallback.kernel, stride_count=fallback.stride_count)
    return guarded_program(fallback, alternate, guard, condition, opposite)
