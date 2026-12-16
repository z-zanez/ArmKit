"""Source references and ordered memory operations on caller-owned storage."""

from collections import OrderedDict
import inspect
import os
import threading
import weakref

from .ir import Kernel, Tensor, as_tensor, input_tensor
from .types import DType, TensorType, broadcast_shape
from .atomic_memory import atomic_instruction
from .lowering import Value
from .reference_views import VIEW_OPS, reference_root


class Buffer:
    """Annotate a JIT array parameter as reference storage for memory operations.

    Shape and dtype are inferred from the caller, as for ordinary tensor inputs.
    A reference must be explicitly loaded; it is not an immutable tensor value.
    """


def is_buffer_annotation(annotation, function=None):
    if annotation is Buffer: return True
    if not isinstance(annotation, str) or function is None: return False
    # Resolve postponed marker names without evaluating arbitrary annotations.
    from types import ModuleType
    parts = annotation.split('.')
    if not parts or any(not part.isidentifier() for part in parts): return False
    value = function.__globals__.get(parts[0])
    for part in parts[1:]:
        if not isinstance(value, ModuleType): return False
        value = vars(value).get(part)
    return value is Buffer


def is_reference(node):
    return isinstance(node, Tensor) and (node.op == 'buffer_input' or node.op in VIEW_OPS)


def buffer_input(name, shape, dtype='f32'):
    value = input_tensor(name, shape, dtype)
    return Tensor('buffer_input', value.type, attrs=value.attrs)


def parameter_like(name, value):
    from .ir import region_input
    return region_input(name,value.shape,value.dtype,reference=is_reference(value))


def region_captures(captures):
    captures = tuple(captures)
    if not any(is_reference(value) for value in captures): return captures
    # Identity is a graph node, not a random attribute: serialization remains
    # deterministic, while separate effectful invocations cannot be CSE'd.
    anchor = Tensor('memory_anchor', TensorType((), DType.I32))
    return captures + (anchor,)


def _source_only():
    raise RuntimeError('memory operations must be traced inside @kernel')


def load(buffer, index, *, mask=None, other=0):
    """Read a snapshot from flat element indices; inactive lanes return other."""
    return _source_only()


def store(buffer, index, value, *, mask=None):
    """Write active lanes in row-major order, without atomic synchronization."""
    return _source_only()


def load_block(buffer, offsets, block_shape, *, other=0):
    """Read a logical rectangular block, padding out-of-bounds elements."""
    return _source_only()


def store_block(buffer, offsets, value, *, block_shape=None):
    """Write a logical rectangular block, skipping out-of-bounds elements."""
    return _source_only()


def atomic_load(buffer, index, *, mask=None, other=0, order='acquire'):
    return _source_only()


def atomic_store(buffer, index, value, *, mask=None, order='release'):
    return _source_only()


def atomic_add(buffer, index, value, *, mask=None, other=0, order='acq_rel'):
    return _source_only()


def atomic_and(buffer, index, value, *, mask=None, other=0, order='acq_rel'):
    return _source_only()


def atomic_or(buffer, index, value, *, mask=None, other=0, order='acq_rel'):
    return _source_only()


def atomic_xor(buffer, index, value, *, mask=None, other=0, order='acq_rel'):
    return _source_only()


def atomic_min(buffer, index, value, *, mask=None, other=0, order='acq_rel'):
    return _source_only()


def atomic_max(buffer, index, value, *, mask=None, other=0, order='acq_rel'):
    return _source_only()


def atomic_exchange(buffer, index, value, *, mask=None, other=0, order='acq_rel'):
    return _source_only()


def atomic_cas(buffer, index, expected, desired, *, mask=None, other=0, order='acq_rel', failure_order=None):
    return _source_only()


SOURCE_OPERATIONS = {atomic_load: 'load', atomic_store: 'store', atomic_add: 'add',
                     atomic_and: 'and', atomic_or: 'or', atomic_xor: 'xor',
                     atomic_min: 'min', atomic_max: 'max',
                     atomic_exchange: 'exchange', atomic_cas: 'cas', load: 'read', store: 'write',
                     load_block: 'read', store_block: 'write'}

STORE_OPERATIONS = frozenset(('store', 'write'))


def memory_instruction(operation, *args, order=None, failure_order=None, **kwargs):
    if operation in {'read', 'write'}:
        from .reference_memory import reference_instruction
        if order is not None or failure_order is not None:
            raise ValueError('ordinary memory operations have no atomic ordering')
        return reference_instruction(operation, *args, **kwargs)
    return atomic_instruction(operation, *args, order=order, failure_order=failure_order, **kwargs)


def memory_shape(operands):
    shape = ()
    for value in operands: shape = broadcast_shape(shape, value.shape)
    return shape


def memory_operation(previous, buffer, index, *values, operation, order=None, failure_order=None,
                     mask=None, other=0):
    if not isinstance(previous, Tensor) or is_reference(previous) or previous.shape or previous.dtype != DType.I32:
        raise TypeError('memory dependency requires a scalar INT32 token')
    if not is_reference(buffer): raise TypeError('memory access requires an explicit buffer reference')
    index = as_tensor(index, 'i32')
    if is_reference(index) or index.dtype != DType.I32:
        raise TypeError('memory index must be INT32')
    values = tuple(as_tensor(value, buffer.dtype) for value in values)
    if any(value.dtype != buffer.dtype or is_reference(value) for value in values):
        raise TypeError('memory update values must match the buffer dtype')
    # The public default zero also denotes False for Boolean storage.
    if buffer.dtype == DType.BOOL and type(other) is int and other == 0: other = False
    fallback = as_tensor(other, buffer.dtype)
    if is_reference(fallback) or fallback.dtype != buffer.dtype:
        raise TypeError('masked memory fallback must match the buffer dtype')
    active = as_tensor(True if mask is None else mask, 'bool')
    if is_reference(active) or active.dtype != DType.BOOL:
        raise TypeError('memory mask must be Boolean')
    shape = memory_shape((index, *values, active, fallback))
    checked = memory_instruction(operation, Value('index', 'i64'),
        *(Value('arg_' + str(i), value.dtype.value) for i, value in enumerate(values)),
        result=None if operation in STORE_OPERATIONS else Value('old', buffer.dtype.value),
        order=order, failure_order=failure_order)
    attrs = tuple((key, value) for key, value in checked.attrs.items() if key != 'output')
    operands = (previous, buffer, index, *values)
    if mask is not None or shape:
        attrs += (('masked', True),)
        operands += (active, fallback)
    return Tensor('memory_' + operation,
        TensorType(() if operation in STORE_OPERATIONS else shape,
                   DType.I32 if operation in STORE_OPERATIONS else buffer.dtype),
        operands, attrs)


def memory_token(value):
    if not isinstance(value, Tensor) or value.op not in MEMORY_OPS:
        raise TypeError('memory token requires a memory operation')
    return Tensor('memory_token', TensorType((), DType.I32), (value,))


MEMORY_OPS = frozenset('memory_' + name for name in SOURCE_OPERATIONS.values())


def trace_call(function, args, kwargs, previous):
    bound = inspect.signature(function).bind(*args, **kwargs)
    bound.apply_defaults()
    fields = bound.arguments
    if function is load_block or function is store_block:
        from .block_memory import block_coordinates
        shape = fields['block_shape']
        if shape is None:
            shape = fields['value'].shape if isinstance(fields['value'], Tensor) else ()
        index, mask = block_coordinates(fields['buffer'], fields['offsets'], shape)
        for name in ('value', 'other'):
            value = fields.get(name)
            if isinstance(value, Tensor) and broadcast_shape(value.shape, index.shape) != index.shape:
                raise ValueError('block values and padding must broadcast to the block shape')
        fields = {**fields, 'index': index, 'mask': mask}
    values = tuple(fields[key] for key in ('value', 'expected', 'desired') if key in fields)
    value = memory_operation(previous, fields['buffer'], fields['index'], *values,
        operation=SOURCE_OPERATIONS[function], order=fields.get('order'),
        failure_order=fields.get('failure_order'), mask=fields['mask'], other=fields.get('other', 0))
    return value, memory_token(value)


def rebuild_memory(op, args, attrs):
    if op == 'memory_anchor':
        if args or attrs: raise ValueError('memory scope anchor has no operands or attributes')
        return Tensor(op, TensorType((), DType.I32))
    if op == 'memory_token':
        if len(args) != 1 or attrs: raise ValueError('invalid memory token')
        return memory_token(args[0])
    if op not in MEMORY_OPS or len(args) < 3: raise ValueError('invalid memory operation')
    attrs = dict(attrs)
    if 'masked' in attrs:
        if attrs.pop('masked') is not True or len(args) < 5:
            raise ValueError('invalid masked memory operation')
        return memory_operation(*args[:-2], operation=op.removeprefix('memory_'),
                                mask=args[-2], other=args[-1], **attrs)
    return memory_operation(*args, operation=op.removeprefix('memory_'), **attrs)


_EFFECT_SUMMARIES = threading.local()
_EFFECT_SUMMARY_LIMIT = 64


def _effect_summary_cache():
    pid = os.getpid()
    if getattr(_EFFECT_SUMMARIES, 'pid', None) != pid:
        _EFFECT_SUMMARIES.pid = pid
        _EFFECT_SUMMARIES.entries = OrderedDict()
    return _EFFECT_SUMMARIES.entries


def _reference_effects(kernel):
    # Only static graph facts are shared; callers receive fresh dictionaries.
    cache = _effect_summary_cache() if type(kernel) is Kernel else None
    if cache is not None:
        key = weakref.ref(kernel)
        if key in cache:
            cache.move_to_end(key)
            effects, modes = cache[key]
            return dict(effects), dict(modes)
    result = _analyze_reference_effects(kernel)
    if cache is not None and all(type(node) is Tensor for node in kernel.nodes):
        cache[key] = tuple(result[0].items()), tuple(result[1].items())
        while len(cache) > _EFFECT_SUMMARY_LIMIT:
            cache.popitem(last=False)
    return result


def _analyze_reference_effects(kernel):
    """Resolve captured references to root ABI inputs, without copying storage."""
    from .control_flow import regions
    result = {}
    modes = {}
    def visit(graph, bindings):
        seen = set()
        for node in graph.nodes:
            if node.op in MEMORY_OPS:
                name = bindings[reference_root(node.args[1])]
                mode = 'plain' if node.op in {'memory_read', 'memory_write'} else 'atomic'
                if name in modes and modes[name] != mode:
                    raise ValueError('a reference buffer cannot mix ordinary and atomic access')
                modes[name] = mode
                read, write = result.get(name, (False, False))
                result[name] = (read or node.op not in {'memory_store', 'memory_write'},
                                write or node.op not in {'memory_load', 'memory_read'})
            children = regions(node)
            if not children: continue
            key = (node.op, node.args, tuple((k, v) for k, v in node.attrs if k != 'output_index'))
            if key in seen: continue
            seen.add(key)
            start = 1 if node.op == 'conditional_result' else node.attr('state_count') + (node.op == 'loop_result')
            captured = {f'capture_{i}': bindings[reference_root(value)] for i, value in enumerate(node.args[start:])
                        if is_reference(value)}
            for _, child in children:
                visit(child, {parameter: captured[parameter.attr('name')]
                              for parameter in child.inputs if is_reference(parameter)})
    visit(kernel, {node: node.attr('name') for node in kernel.inputs if is_reference(node)})
    return result, modes


def accesses(kernel):
    return _reference_effects(kernel)[0]


def reference_modes(kernel):
    """Atomic/plain access classification derived through all reference captures."""
    return _reference_effects(kernel)[1]


def validate_bindings(kernel, arrays):
    import numpy as np
    if not any(is_reference(node) for node in kernel.inputs): return
    effects = accesses(kernel)
    for node in kernel.inputs:
        if not is_reference(node): continue
        name = node.attr('name')
        array = arrays[name]
        if not array.flags.aligned or not array.flags.c_contiguous:
            raise ValueError('buffer references require aligned, C-contiguous storage')
        if effects.get(name, (False, False))[1] and not array.flags.writeable:
            raise ValueError('modified buffer reference requires writable storage')
        if any(other != name and np.shares_memory(array, value) for other, value in arrays.items()):
            raise ValueError('reference buffers cannot alias other ABI input slots')


def interpret_operation(node, args):
    """Serial NumPy oracle; not an implementation of concurrent atomics."""
    import numpy as np
    from .atomic_memory import ATOMIC_BOUNDS_STATUS
    if dict(node.attrs).get('masked', False):
        return interpret_masked_operation(node, args)
    buffer, index = args[1], int(args[2])
    if not 0 <= index < buffer.size:
        raise RuntimeError(f'kernel returned status {ATOMIC_BOUNDS_STATUS}')
    flat = buffer.flat
    operation = node.op.removeprefix('memory_')
    if operation == 'write':
        flat[index] = args[3]
        return np.asarray(0, dtype='i4')
    old = np.array(flat[index], copy=True)
    if operation in {'store', 'exchange'}: flat[index] = args[3]
    elif operation == 'add': flat[index] = np.add(old, args[3], dtype=buffer.dtype)
    elif operation in {'and', 'or', 'xor', 'min', 'max'}:
        flat[index] = _integer_atomic_update(operation, old, args[3])
    elif operation == 'cas':
        if old.tobytes() == np.asarray(args[3], dtype=buffer.dtype).tobytes(): flat[index] = args[4]
    return np.asarray(0, dtype='i4') if operation == 'store' else old


def _integer_atomic_update(operation, old, value):
    import numpy as np
    return {'and': np.bitwise_and, 'or': np.bitwise_or, 'xor': np.bitwise_xor,
            'min': np.minimum, 'max': np.maximum}[operation](old, value)


def interpret_masked_operation(node, args):
    import numpy as np
    from .atomic_memory import ATOMIC_BOUNDS_STATUS
    buffer = args[1]
    indexed, *rest = np.broadcast_arrays(*args[2:])
    values, mask, fallback = rest[:-2], rest[-2], rest[-1]
    result = np.array(fallback, dtype=buffer.dtype, copy=True)
    flat = buffer.flat
    operation = node.op.removeprefix('memory_')
    for lane in np.ndindex(indexed.shape):
        if not mask[lane]: continue
        index = int(indexed[lane])
        if not 0 <= index < buffer.size:
            raise RuntimeError(f'kernel returned status {ATOMIC_BOUNDS_STATUS}')
        if operation == 'write':
            flat[index] = values[0][lane]
            continue
        old = np.array(flat[index], copy=True)
        result[lane] = old
        if operation in {'store', 'exchange'}: flat[index] = values[0][lane]
        elif operation == 'add': flat[index] = np.add(old, values[0][lane], dtype=buffer.dtype)
        elif operation in {'and', 'or', 'xor', 'min', 'max'}:
            flat[index] = _integer_atomic_update(operation, old, values[0][lane])
        elif operation == 'cas' and old.tobytes() == np.asarray(values[0][lane], dtype=buffer.dtype).tobytes():
            flat[index] = values[1][lane]
    return np.asarray(0, dtype='i4') if operation in STORE_OPERATIONS else result
