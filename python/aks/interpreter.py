"""NumPy reference execution, independent of scalar/Arm code generation."""

import numpy as np
from .indexing import decode_index
from .bfloat16 import as_bfloat16
from .integer import INTEGER_OPS


def interpret(kernel, inputs):
    from .source_memory import is_reference
    from .reference_views import VIEW_OPS, InterpretedReferenceView
    values = {}
    loops = {}
    conditionals = {}
    whiles = {}
    orderings = {}
    binary = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "pow": np.power,
              "div": np.divide, "lt": np.less, "gt": np.greater,
              "le": np.less_equal, "ge": np.greater_equal, "eq": np.equal, "ne": np.not_equal,
              "logical_and": np.logical_and, "logical_or": np.logical_or, "logical_xor": np.logical_xor}
    unary = {"exp": np.exp, "log": np.log, "sqrt": np.sqrt, "tanh": np.tanh, "sin": np.sin, "cos": np.cos, "abs": np.abs,
             "floor": np.floor, "ceil": np.ceil, "trunc": np.trunc, "round_even": np.rint,
             "logical_not": np.logical_not}
    for node in kernel.nodes:
        args = [values[a] for a in node.args]
        dtype = node.dtype.numpy_name
        if node.op == 'assertion':
            from .assertions import assertion_status, KernelAssertionError
            if not bool(args[1]):
                message, location = node.attr('message'), node.attr('location')
                raise KernelAssertionError(assertion_status(message, location), f'{location}: {message}')
            value = np.asarray(0, dtype='i4')
        elif node.op == 'after': value = args[1]
        elif node.op == 'shape_guard': value = args[0]
        elif node.op == 'axis_extent': value = np.asarray(args[0].shape[node.attr('axis')],dtype='i4')
        elif node.op == 'axis_indices': value = np.arange(args[0].shape[node.attr('axis')],dtype='i4')
        elif node.op in {'take','segment_sum','bounds_check'}:
            from .segmented import interpret as interpret_segmented
            value = interpret_segmented(node,args)
        elif node.op in {"input", "buffer_input"}: value = inputs[node.attr("name")]
        elif node.op in VIEW_OPS: value = InterpretedReferenceView(args[0], node)
        elif node.op in {'memory_token', 'memory_anchor'}: value = np.asarray(0, dtype='i4')
        elif node.op.startswith('memory_'):
            from .source_memory import interpret_operation
            value = interpret_operation(node, args)
        elif node.op == 'conditional_result':
            from .control_flow import conditional_key
            from .ir import Kernel
            key = conditional_key(node)
            if key not in conditionals:
                field = 'true_body' if bool(args[0]) else 'false_body'
                region = Kernel.from_json(node.attr(field))
                conditionals[key] = interpret(region, {f'capture_{i}': a for i, a in enumerate(args[1:])})
            value = conditionals[key][node.attr('output_index')]
        elif node.op == 'while_result':
            from .control_flow import while_key, regions
            key = while_key(node)
            if key not in whiles:
                condition, body = (region for _, region in regions(node))
                count = node.attr('state_count')
                state = tuple(np.array(a, copy=True) for a in args[:count])
                captured = {f'capture_{i}': a for i, a in enumerate(args[count:])}
                while True:
                    bindings = dict(captured)
                    bindings.update((f'state_{i}', a) for i, a in enumerate(state))
                    if not bool(interpret(condition, bindings)[0]): break
                    state = interpret(body, bindings)
                whiles[key] = state
            value = whiles[key][node.attr('output_index')]
        elif node.op == 'loop_result':
            from .control_flow import loop_key, loop_region
            key = loop_key(node)
            if key not in loops:
                region, count = loop_region(node), node.attr('state_count')
                state = tuple(np.array(a, copy=True) for a in args[1:count + 1])
                captured = {f'capture_{i}': a for i, a in enumerate(args[count + 1:])}
                for index in range(max(int(args[0]), 0)):
                    bindings = dict(captured, iteration=np.asarray(index, dtype='i4'))
                    bindings.update((f'state_{i}', a) for i, a in enumerate(state))
                    state = interpret(region, bindings)
                loops[key] = state
            value = loops[key][node.attr('output_index')]
        elif node.op == "constant":
            value = as_bfloat16(node.attr("value")) if node.dtype.value == 'bf16' else np.asarray(node.attr("value"), dtype=dtype)
        elif node.op == 'constant_table':
            value = as_bfloat16(node.attr('values')) if node.dtype.value == 'bf16' else np.asarray(node.attr('values'),dtype=dtype)
        elif node.op == 'arange':
            value = np.arange(node.attr('start'), node.attr('stop'), node.attr('step'), dtype=np.int64).astype(np.int32)
        elif node.op in INTEGER_OPS:
            wide = [np.asarray(a, dtype=np.int64) for a in args]
            a = wide[0]
            if node.op == 'bit_not': value = np.bitwise_not(a)
            elif node.op in {'floor_div', 'modulo'}:
                b = wide[1]
                safe_b = np.where(b == 0, 1, b)
                value = (np.floor_divide if node.op == 'floor_div' else np.remainder)(a, safe_b)
                value = np.where(b == 0, 0 if node.op == 'floor_div' else a, value)
            elif node.op in {'shift_left', 'shift_right'}:
                count = wide[1] & (31 if node.dtype.value == 'i32' else 7)
                value = (np.left_shift if node.op == 'shift_left' else np.right_shift)(a, count)
            else:
                value = {'bit_and': np.bitwise_and, 'bit_or': np.bitwise_or,
                         'bit_xor': np.bitwise_xor}[node.op](*wide)
            value = value.astype(dtype)
        elif node.op in binary:
            operands = [a.astype(np.float32) for a in args] if node.dtype.value in {'f16', 'bf16'} else args
            value = binary[node.op](*operands)
        elif node.op in unary:
            value = unary[node.op](args[0].astype(np.float32) if node.dtype.value in {'f16', 'bf16'} else args[0])
        elif node.op == 'fma':
            from .fma_reference import reference_fma
            value = reference_fma(*args)
        elif node.op == 'bitcast': value = args[0].view(dtype)
        elif node.op == "cast":
            if dict(node.attrs).get("saturate"):
                bounds = np.iinfo(dtype)
                # FP64 represents INT32 endpoints exactly; FP32 does not.
                value = np.nan_to_num(args[0].astype(np.float64), nan=0,
                                      posinf=bounds.max, neginf=bounds.min)
                rounding = {"nearest_even": np.rint, "trunc": np.trunc, "floor": np.floor, "ceil": np.ceil}
                value = np.clip(rounding[node.attr("rounding")](value), bounds.min, bounds.max).astype(dtype)
            else:
                value = as_bfloat16(args[0]) if node.dtype.value == 'bf16' else args[0].astype(dtype)
        elif node.op == "transpose": value = args[0].transpose(node.attr("axes"))
        elif node.op == "reshape": value = args[0].reshape(node.shape, order="C")
        elif node.op == 'window':
            axis, size = node.attr('axis'), node.attr('size')
            value = np.zeros(node.shape, dtype=dtype)
            for position in np.ndindex(node.shape):
                source = list(position[:-1])
                source[axis] = position[axis]*node.attr('stride') + position[-1]*node.attr('dilation') - node.attr('padding')[0]
                if 0 <= source[axis] < args[0].shape[axis]: value[position] = args[0][tuple(source)]
        elif node.op == 'fold':
            axis, step, dilation = node.attr('axis'),node.attr('stride'),node.attr('dilation')
            value = np.zeros(node.shape,dtype=dtype)
            for position in np.ndindex(node.shape):
                for offset in range(args[0].shape[-1]):
                    delta = position[axis]+node.attr('padding')[0]-offset*dilation
                    window, remainder = divmod(delta,step)
                    if remainder or not 0 <= window < args[0].shape[axis]: continue
                    source = list(position)+( [offset] )
                    source[axis] = window
                    with np.errstate(over='ignore',invalid='ignore'):
                        value[position] = np.add(value[position],args[0][tuple(source)],dtype=dtype)
        elif node.op == "broadcast_to": value = np.broadcast_to(args[0], node.shape)
        elif node.op == "index": value = args[0][decode_index(node.attr("index"))]
        elif node.op == "select": value = np.where(*args)
        elif node.op == "gather":
            source, indices, mask, other = args
            indices, mask, other = np.broadcast_arrays(indices, mask, other)
            wide_indices = indices.astype(np.int64, copy=False)
            valid = mask & (wide_indices >= 0) & (wide_indices < source.shape[0])
            value = np.array(other, dtype=dtype, copy=True)
            value[valid] = source[indices[valid]]
        elif node.op == "scatter":
            base, indices, updates, mask = args
            indices, updates, mask = np.broadcast_arrays(indices, updates, mask)
            value = np.array(base, dtype=dtype, copy=True)
            reduction = node.attr("reduction")
            for position in np.ndindex(indices.shape):
                index = int(indices[position])
                if not mask[position] or not 0 <= index < value.size: continue
                term = updates[position]
                if reduction == "replace": value[index] = term
                elif reduction == "add": value[index] = np.add(value[index], term, dtype=dtype)
                else:
                    old = value[index]
                    result = (np.maximum if reduction == "max" else np.minimum)(old, term)
                    if node.dtype.floating and old == 0 and term == 0:
                        negative = (np.signbit(old) and np.signbit(term) if reduction == "max"
                                    else np.signbit(old) or np.signbit(term))
                        result = -0.0 if negative else 0.0
                    value[index] = result
        elif node.op == "cumsum":
            axis = node.attr("axis")
            source = np.moveaxis(args[0], axis, 0).astype(dtype)
            scanned = np.empty(source.shape, dtype=dtype)
            accumulator = np.zeros(source.shape[1:], dtype=dtype)
            positions = range(source.shape[0] - 1, -1, -1) if node.attr("reverse") else range(source.shape[0])
            for position in positions:
                if node.attr("exclusive"): scanned[position] = accumulator
                accumulator = np.add(accumulator, source[position], dtype=dtype)
                if not node.attr("exclusive"): scanned[position] = accumulator
            value = np.moveaxis(scanned, 0, axis)
        elif node.op in {"order_values", "order_indices"}:
            key = (node.args[0], node.attrs)
            if key not in orderings:
                axis = node.attr("axis")
                source = np.moveaxis(args[0], axis, -1)
                count = source.shape[-1] if node.attr("k") is None else node.attr("k")
                selected = np.empty(source.shape[:-1] + (count,), dtype=np.int32)
                result = np.empty(selected.shape, dtype=args[0].dtype)
                for coordinates in np.ndindex(source.shape[:-1]):
                    row = source[coordinates]
                    def order_key(i):
                        value = float(row[i]) if node.args[0].dtype.floating else int(row[i])
                        nan = np.isnan(value)
                        return (not nan, 0 if nan else (-value if node.attr("descending") else value), i)
                    indices = sorted(range(len(row)), key=order_key)[:count]
                    selected[coordinates] = indices
                    result[coordinates] = row[indices]
                orderings[key] = (np.moveaxis(result, -1, axis), np.moveaxis(selected, -1, axis))
            value = orderings[key][node.op == "order_indices"]
        elif node.op in {"argmax", "argmin"}:
            # NumPy's first-index/first-NaN policy is the independent reference.
            source = args[0].astype(np.float32) if node.args[0].dtype.value == 'bf16' else args[0]
            value = getattr(np, node.op)(source, axis=node.attr("axis"), keepdims=node.attr("keepdims")).astype(np.int32)
        elif node.op == "sum" and dict(node.attrs).get("order") == "reassociated":
            value = args[0].sum(axis=node.attr("axis"), keepdims=node.attr("keepdims"), dtype=dtype)
        elif node.op in {"sum", "max", "min"}:
            axis = node.attr("axis")
            source = np.moveaxis(args[0], axis, 0).astype(dtype)
            floating = node.dtype.floating
            if node.op == "sum": identity = 0
            elif floating: identity = -np.inf if node.op == "max" else np.inf
            else: identity = np.iinfo(dtype).min if node.op == "max" else np.iinfo(dtype).max
            value = np.full(source.shape[1:], identity, dtype=dtype)
            for term in source:
                if node.op == "sum": value = np.add(value, term, dtype=dtype)
                else:
                    result = (np.maximum if node.op == "max" else np.minimum)(value, term)
                    if floating:
                        both_zero = (value == 0) & (term == 0)
                        negative = (np.signbit(value) & np.signbit(term) if node.op == "max"
                                    else np.signbit(value) | np.signbit(term))
                        zero = np.copysign(np.zeros_like(value), np.where(negative, -1., 1.)).astype(dtype)
                        result = np.where(both_zero, zero, result)
                    value = result
            if node.attr("keepdims"): value = np.expand_dims(value, axis)
        elif node.op in {"matmul", "batched_matmul"}:
            value = args[0].astype(dtype) @ args[1].astype(dtype)
        elif node.op == "block_scaled_matmul":
            a, b, scale_a, scale_b = args
            bm, bn, bk = node.attr("block")
            value = np.zeros(node.shape, dtype=np.float32)
            for start in range(0, a.shape[1], bk):
                group = start // bk
                partial = (a[:, start:start + bk].astype(np.int64)
                           @ b[start:start + bk, :].astype(np.int64)).astype(np.int32)
                left = scale_a[np.arange(a.shape[0]) // bm, group][:, None]
                right = scale_b[group, np.arange(b.shape[1]) // bn][None, :]
                contribution = partial.astype(np.float32) * left
                contribution = contribution * right
                value = value + contribution
        else: raise NotImplementedError(node.op)
        values[node] = (value if is_reference(node) else
                        as_bfloat16(value) if node.dtype.value == 'bf16' else np.asarray(value, dtype=dtype))
    # Outputs own their storage; a view or input-only kernel cannot alias inputs.
    return tuple(np.array(values[n], copy=True, order="C") for n in kernel.outputs)
