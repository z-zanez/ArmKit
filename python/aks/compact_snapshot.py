"""Narrow immutable snapshots with unchanged logical read boundaries."""
import math


def reserve(lowerer, node):
    if node.dtype.value not in {'f16', 'bf16'} or node in lowerer.materialized:
        return False
    lowerer.materialized[node] = (lowerer.reserve_workspace(math.prod(node.shape) * 2), node.dtype.value)
    return True


def load_vector(lowerer, node, indices, axis, predicate, body):
    offset = lowerer.materialized_offset(node, indices, body)
    if axis < 0:
        value = lowerer.emit(body, 'workspace_load', lowerer.materialized[node][1], offset)
        value = lowerer.cast(body, value, 'f32')
        return lowerer.emit(body, 'arm_splat', 'vf32', value)
    lanes = lowerer.emit(body, 'arm_index_i32', 'vi32',
                         lowerer.const(body, 0, 'i32'), lowerer.const(body, 1, 'i32'))
    zero = lowerer.emit(body, 'arm_splat', 'vf32', lowerer.const(body, 0, 'f32'))
    stride = math.prod(node.shape[axis + 1:]) if axis >= 0 else 0
    value = lowerer.emit(body, 'arm_gather', 'vf32', predicate, lanes, zero,
                         lowerer.const(body, stride), offset, dynamic_workspace=True,
                         memory_storage=lowerer.materialized[node][1], storage=node.dtype.value,
                         index_extent=lowerer.lanes, non_unit_stride=stride != 1,
                         unit_stride=stride == 1)
    if axis >= 0 and stride != 1 and node.dtype.value == 'bf16':
        value = lowerer.emit(body, 'arm_bfloat_round', 'vf32', predicate, value)
    return value
