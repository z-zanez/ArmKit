"""Test-only direct reverse reads without changing computation traversal."""
from contextlib import contextmanager
from unittest.mock import patch

from aks.access_analysis import AccessAnalysis
from aks.arm import ArmVectorLowerer
from aks.lowering import Instruction


ordinary_read = ArmVectorLowerer.direct_read_view
ordinary_load = ArmVectorLowerer.load_view


def eligible(lowerer, node, axis):
    if (lowerer.schedule.matrix_engine != 'sve' or lowerer.schedule.vector_loop != 'masked'
            or getattr(lowerer, 'dot', None) is not None or lowerer.region_plan or lowerer.buffer_refs
            or axis < 0 or node.shape[axis] <= 1):
        return False
    fact = AccessAnalysis().view(node)
    return fact is not None and not fact.axes[axis].constant and abs(fact.axes[axis].multiplier) == 1


def read_condition(lowerer, node, axis, body):
    direct = ordinary_read(lowerer, node, axis, body)
    if not eligible(lowerer, node, axis):
        return direct
    stride = lowerer.view_stride(node, axis, body)
    reverse = lowerer.binary(body, 'eq', stride, lowerer.const(body, -1), 'bool')
    return lowerer.emit(body, 'logical_or', 'bool', direct, reverse)


def load(lowerer, node, indices, varying_axis, predicate, body, *, direct_access=None):
    if direct_access is not None or not eligible(lowerer, node, varying_axis):
        return ordinary_load(lowerer, node, indices, varying_axis, predicate, body, direct_access=direct_access)
    normal = []
    value = ordinary_load(lowerer, node, indices, varying_axis, predicate, normal)
    loads = [i for i, ins in enumerate(normal) if ins.op in {'arm_packed_load', 'arm_half_load', 'arm_integer_load'}]
    if not loads:
        body.extend(normal)
        return value
    if len(loads) != 1:
        raise AssertionError('a view read must have one storage load')
    index = loads[0]
    instruction = normal[index]
    body.extend(normal[:index])
    stride = lowerer.view_stride(node, varying_axis, body)
    reverse = lowerer.binary(body, 'eq', stride, lowerer.const(body, -1), 'bool')
    fast = []
    lanes = lowerer.emit(fast, 'arm_index_i32', 'vi32', lowerer.const(fast, 0, 'i32'),
                         lowerer.const(fast, 1, 'i32'))
    dtype, storage = value.dtype, node.dtype.value
    if dtype == 'vpred':
        zero = lowerer.emit(fast, 'arm_predicate', 'vpred', lowerer.const(fast, 0))
    else:
        zero = lowerer.emit(fast, 'arm_splat' if dtype == 'vf32' else 'arm_splat_i32', dtype,
                             lowerer.const(fast, 0, 'f32' if dtype == 'vf32' else 'i32'))
    reversed_value = lowerer.emit(fast, 'arm_gather', dtype, predicate, lanes, zero,
        lowerer.const(fast, -1), instruction.args[2], input=instruction.attrs['input'],
        storage=storage, affine_view=True, index_extent=lowerer.lanes)
    result = lowerer.value(dtype)
    body.append(Instruction('if_values', args=(reverse, reversed_value, value),
        attrs={'results': (result,), 'then_count': len(fast)}, body=fast + normal[index:]))
    return result


@contextmanager
def candidate():
    with patch.object(ArmVectorLowerer, 'direct_read_view', read_condition), \
            patch.object(ArmVectorLowerer, 'load_view', load):
        yield
