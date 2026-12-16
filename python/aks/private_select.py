"""Select a private snapshot address before issuing a lane-uniform load."""
import math
from .indexing import index_map
from .integer import INTEGER_OPS


def lower(driver, node, indices, axis, predicate, body):
    if (node.op != 'select' or node.dtype.value not in {'f32', 'bf16', 'i32'}
            or node in driver.materialized or node in driver.region_values
            or node in driver.filling_materialized):
        return None
    from .sve_reduction import unit_reshape_axes

    def condition_safe(value, seen):
        if value in seen or len(seen) >= 64:
            return False
        if value in driver.filling_materialized:
            return False
        if value in driver.materialized or value in driver.region_values:
            return value.dtype.value in {'i32', 'bool'}
        if value.op == 'after':
            return (driver.completed_capture_effect(value.args[0])
                    and condition_safe(value.args[1], seen | {value}))
        safe = {'constant', 'arange', 'reshape', 'transpose', 'broadcast_to',
                'add', 'sub', 'mul', 'lt', 'le', 'gt', 'ge', 'eq', 'ne',
                'logical_and', 'logical_or', 'logical_xor', 'logical_not', 'select'} | INTEGER_OPS
        return (value.dtype.value in {'i32', 'bool'} and value.op in safe
                and all(condition_safe(arg, seen | {value}) for arg in value.args))

    count, leaves = 0, []
    def plan(value, direction):
        nonlocal count
        count += 1
        if count > 128 or value in driver.filling_materialized:
            return None
        if direction >= 0 and value.shape[direction] == 1:
            direction = -1
        if value in driver.materialized:
            storage = driver.materialized[value][1]
            stride = 0 if direction < 0 else math.prod(value.shape[direction+1:])
            if value.dtype != node.dtype or stride not in {0, 1}:
                return None
            leaves.append((storage, stride))
            return ('leaf', value, direction)
        if value.op == 'after' and driver.completed_capture_effect(value.args[0]):
            child = plan(value.args[1], direction)
            return ('after', value, child) if child is not None else None
        if value.op == 'select':
            cond, yes, no = value.args
            shift = len(value.shape)-len(cond.shape)
            cond_axis = direction-shift if direction >= shift else -1
            if ((cond_axis >= 0 and cond.shape[cond_axis] != 1)
                    or not condition_safe(cond, set())):
                return None
            children = []
            for arg in (yes, no):
                shift = len(value.shape)-len(arg.shape)
                child = plan(arg, direction-shift if direction >= shift else -1)
                if child is None:
                    return None
                children.append(child)
            return ('select', value, *children)
        if value.op == 'transpose':
            child = plan(value.args[0], value.attr('axes')[direction] if direction >= 0 else -1)
            return ('transpose', value, child) if child is not None else None
        if value.op == 'broadcast_to':
            shift = len(value.shape)-len(value.args[0].shape)
            child = plan(value.args[0], direction-shift if direction >= shift else -1)
            return ('broadcast', value, child) if child is not None else None
        if value.op == 'reshape':
            source = value.args[0]
            mapped = unit_reshape_axes(source.shape, value.shape)
            contiguous = (direction == len(value.shape)-1 and direction >= 0 and source.shape
                          and value.shape[-1] > 0 and source.shape[-1] % value.shape[-1] == 0)
            if mapped is not None:
                source_axis = next((i for i, output in mapped.items() if output == direction), -1)
            elif contiguous:
                source_axis = len(source.shape)-1
            else:
                return None
            child = plan(source, source_axis)
            return ('reshape', value, child, mapped) if child is not None else None
        if value.op == 'index':
            mapped = index_map(value.args[0].shape, value.attr('index'))
            source_axis = -1
            for position, (output_axis, _, step) in enumerate(mapped):
                if output_axis == direction and direction >= 0:
                    if step != 1:
                        return None
                    source_axis = position
            child = plan(value.args[0], source_axis)
            return ('index', value, child) if child is not None else None
        return None

    tree = plan(node, axis)
    if tree is None or len({storage for storage, _ in leaves}) != 1:
        return None
    storage = leaves[0][0]
    if storage not in {'f32', 'bf16', 'i32'}:
        return None

    def address(item, coordinates):
        kind, value = item[:2]
        coordinates = tuple(driver.const(body, 0) if size == 1 else index
                            for size, index in zip(value.shape, coordinates))
        if kind == 'leaf':
            stride = 0 if item[2] < 0 else 1
            return driver.materialized_offset(value, coordinates, body), driver.const(body, stride)
        if kind == 'after':
            return address(item[2], coordinates)
        if kind == 'select':
            cond = value.args[0]
            shift = len(value.shape)-len(cond.shape)
            choice = driver.expression(cond, coordinates[shift:], body, {})
            yes = address(item[2], coordinates[len(value.shape)-len(value.args[1].shape):])
            no = address(item[3], coordinates[len(value.shape)-len(value.args[2].shape):])
            return tuple(driver.emit(body, 'select', 'i64', choice, a, b,
                                     private_selected_address=True) for a, b in zip(yes, no))
        if kind == 'transpose':
            source_indices = [None]*len(coordinates)
            for output, source in enumerate(value.attr('axes')):
                source_indices[source] = coordinates[output]
        elif kind == 'broadcast':
            source_indices = coordinates[len(value.shape)-len(value.args[0].shape):]
        elif kind == 'index':
            source_indices = driver.index_coordinates(value, coordinates, body)
        elif item[3] is not None:
            source_indices = tuple(coordinates[item[3][i]] if i in item[3] else driver.const(body, 0)
                                   for i in range(len(value.args[0].shape)))
        else:
            source_indices = driver.unravel(value.args[0].shape,
                driver.linear_offset(value.shape, coordinates, body), body)
        return address(item[2], tuple(source_indices))

    offset, stride = address(tree, indices)
    lanes = driver.emit(body, 'arm_index_i32', 'vi32', driver.const(body, 0, 'i32'),
                        driver.const(body, 1, 'i32'))
    floating = node.dtype.floating
    dtype = 'vf32' if floating else 'vi32'
    zero = driver.emit(body, 'arm_splat' if floating else 'arm_splat_i32', dtype,
                       driver.const(body, 0, 'f32' if floating else 'i32'))
    value = driver.emit(body, 'arm_gather', dtype, predicate, lanes, zero, stride, offset,
        dynamic_workspace=True, memory_storage=storage, storage=node.dtype.value,
        index_extent=driver.lanes, unit_stride=all(s == 1 for _, s in leaves),
        private_selected_load=True)
    if node.dtype.value == 'bf16':
        value = driver.emit(body, 'arm_bfloat_round', 'vf32', predicate, value)
    return value
