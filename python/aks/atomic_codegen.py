"""Both native exits for checked scalar atomic effects in shared loop IR."""

from .atomic_memory import (ATOMIC_ALIGNMENT_STATUS, ATOMIC_BOUNDS_STATUS,
                            ATOMIC_LAYOUT_STATUS, DTYPES, buffer_ref, failure_order_for)


C_ORDER = {order: '__ATOMIC_' + order.upper() for order in
           ('relaxed', 'acquire', 'release', 'acq_rel', 'seq_cst')}
LLVM_ORDER = dict(relaxed='monotonic', acquire='acquire', release='release',
                  acq_rel='acq_rel', seq_cst='seq_cst')
C_TYPE = dict(i32='int32_t', f32='float', f64='double')
LLVM_TYPE = dict(i32='i32', f32='float', f64='double')


def emit_c(emitter, ins, depth):
    pad, order = '  ' * depth, C_ORDER[ins.attrs['order']]
    if ins.op == 'atomic_fence':
        emitter.lines.append(f'{pad}__atomic_thread_fence({order});')
        return
    ref = buffer_ref(ins)
    access = emitter.atomic_buffers[ref]
    dtype, count = access.dtype, access.count
    ctype, width = C_TYPE[dtype], DTYPES[dtype]
    args = [value.name for value in ins.args]
    index = args[0]
    base = f'arg_{ref.kind}_{ref.slot}'
    qualifier = 'const ' if ins.op == 'atomic_load' else ''
    pointer = f'(({qualifier}{ctype} *){base} + {index})'
    emitter.lines += [
        f'{pad}if ({index} < 0 || {index} >= {count}) return {ATOMIC_BOUNDS_STATUS};',
        f'{pad}if (!{base} || ((uintptr_t){base} & {width - 1})) return {ATOMIC_ALIGNMENT_STATUS};',
    ]
    for stride, expected in access.strides:
        emitter.lines.append(f'{pad}if (arg_stride_{stride} != {expected}) return {ATOMIC_LAYOUT_STATUS};')
    operation = ins.op.removeprefix('atomic_')
    if operation == 'store':
        emitter.lines.append(f'{pad}__atomic_store({pointer}, &{args[1]}, {order});')
        return
    name = ins.result.name
    emitter.lines.append(f'{pad}{ctype} {name};')
    if operation == 'load':
        emitter.lines.append(f'{pad}__atomic_load({pointer}, &{name}, {order});')
    elif operation == 'exchange':
        emitter.lines.append(f'{pad}__atomic_exchange({pointer}, &{args[1]}, &{name}, {order});')
    elif operation == 'cas':
        failure = C_ORDER[ins.attrs['failure_order']]
        emitter.lines += [f'{pad}{name} = {args[1]};',
            f'{pad}__atomic_compare_exchange({pointer}, &{name}, &{args[2]}, false, {order}, {failure});']
    elif dtype == 'i32' and operation in {'add', 'and', 'or', 'xor'}:
        emitter.lines.append(f'{pad}{name} = __atomic_fetch_{operation}({pointer}, {args[1]}, {order});')
    else:
        # Generic builtins compare object representations, including NaN payloads.
        failure = C_ORDER[failure_order_for(ins.attrs['order'])]
        expression = f'{name} + {args[1]}'
        if operation in {'min', 'max'}:
            compare = '<' if operation == 'min' else '>'
            expression = f'{name} {compare} {args[1]} ? {name} : {args[1]}'
        emitter.lines += [f'{pad}__atomic_load({pointer}, &{name}, __ATOMIC_RELAXED);',
            f'{pad}for (;;) {{', f'{pad}  {ctype} {name}_next = {expression};',
            f'{pad}  if (__atomic_compare_exchange({pointer}, &{name}, &{name}_next, false, {order}, {failure})) break;',
            f'{pad}}}']


def _check(emitter, condition, status):
    success, failure = emitter.name(), emitter.name()
    emitter.emit_line(f'br i1 {condition}, label %{success}, label %{failure}')
    emitter.label(failure)
    emitter.emit_line(f'ret i32 {status}')
    emitter.label(success)


def emit_llvm(emitter, ins):
    order = LLVM_ORDER[ins.attrs['order']]
    if ins.op == 'atomic_fence':
        emitter.emit_line(f'fence {order}')
        return
    ref = buffer_ref(ins)
    access = emitter.atomic_buffers[ref]
    dtype, count = access.dtype, access.count
    ty, width = LLVM_TYPE[dtype], DTYPES[dtype]
    args = [emitter.values[value.name] for value in ins.args]
    # Unsigned comparison also rejects negative offsets before forming a pointer.
    _check(emitter, emitter.temp(f'icmp ult i64 {args[0]}, {count}'), ATOMIC_BOUNDS_STATUS)
    base = emitter.pointer(ref.kind + 's', ref.slot)
    address = emitter.temp(f'ptrtoint ptr {base} to i64')
    aligned = emitter.temp(f'and i64 {address}, {width - 1}')
    aligned = emitter.temp(f'icmp eq i64 {aligned}, 0')
    nonnull = emitter.temp(f'icmp ne ptr {base}, null')
    _check(emitter, emitter.temp(f'and i1 {aligned}, {nonnull}'), ATOMIC_ALIGNMENT_STATUS)
    for stride, expected in access.strides:
        _check(emitter, emitter.temp(f'icmp eq i64 {emitter.stride_values[stride]}, {expected}'),
               ATOMIC_LAYOUT_STATUS)
    pointer = emitter.temp(f'getelementptr {ty}, ptr {base}, i64 {args[0]}')
    operation = ins.op.removeprefix('atomic_')
    if operation == 'store':
        emitter.emit_line(f'store atomic {ty} {args[1]}, ptr {pointer} {order}, align {width}')
        return
    if operation == 'load':
        result = emitter.temp(f'load atomic {ty}, ptr {pointer} {order}, align {width}')
    elif operation in {'exchange', 'cas'}:
        bits = f'i{width * 8}'
        values = args[1:] if dtype == 'i32' else [emitter.temp(f'bitcast {ty} {value} to {bits}') for value in args[1:]]
        if operation == 'exchange':
            result = emitter.temp(f'atomicrmw xchg ptr {pointer}, {bits} {values[0]} {order}, align {width}')
        else:
            failure = LLVM_ORDER[ins.attrs['failure_order']]
            pair = emitter.temp(f'cmpxchg ptr {pointer}, {bits} {values[0]}, {bits} {values[1]} {order} {failure}, align {width}')
            result = emitter.temp(f'extractvalue {{ {bits}, i1 }} {pair}, 0')
        if dtype != 'i32': result = emitter.temp(f'bitcast {bits} {result} to {ty}')
    else:
        operation = 'fadd' if operation == 'add' and dtype != 'i32' else operation
        result = emitter.temp(f'atomicrmw {operation} ptr {pointer}, {ty} {args[1]} {order}, align {width}')
    # Loop-carried phi inputs use the shared IR's value name, not a temporary.
    name = ins.result.name
    emitter.emit_line(f'%{name} = select i1 true, {ty} {result}, {ty} {result}')
    emitter.values[name] = '%' + name
