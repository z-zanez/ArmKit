"""Cache-qualified lookahead for bounded, grouped FP32 input streams."""
from dataclasses import replace

from .lowering import Instruction
from .pointwise_groups import uses_groups
from .prefetch_window import bounded_lookahead
from .sme_panel import clone_region


def distance_bytes(kernel, schedule, lanes, cache_bytes):
    if not cache_bytes or cache_bytes <= 0 or not uses_groups(kernel, schedule, lanes):
        return 0
    n = kernel.outputs[0].shape[-1]
    footprint = sum(n * 4 for node in kernel.inputs if node.shape and node.shape[-1] == n)
    # Count inputs only: an output may alias any one of them. Leave half of
    # private L2 for outputs, surrounding work and imperfect cache residency.
    return 4096 if footprint > cache_bytes // 2 else 0


def _walk(body):
    for ins in body:
        yield ins
        yield from _walk(ins.body)


def apply(lowerer, program, target):
    l = lowerer
    if (getattr(l, 'pointwise_direct_reads', False)
            or not uses_groups(l.kernel, l.schedule, l.lanes)):
        return program
    from .cache_locality import private_l2_bytes
    distance = distance_bytes(l.kernel, l.schedule, l.lanes, private_l2_bytes(target))
    if not distance:
        return program
    n = l.output.shape[-1]
    bn = l.schedule.tile[1]
    extent = n // bn
    window = bounded_lookahead(extent, bn, 4, distance)
    if window is None:
        return program
    ahead = window.ahead_iterations

    def insert(body):
        result = []
        for ins in body:
            result.append(replace(ins, body=insert(ins.body)) if ins.body else ins)
            if (ins.op == 'arm_packed_load' and not ins.attrs.get('splat')
                    and len(ins.args) == 5
                    and l.kernel.inputs[ins.attrs['input']].shape[-1] == n):
                result.append(Instruction('arm_stream_prefetch', args=ins.args[1:],
                    attrs={'input': ins.attrs['input'], 'ahead': window.ahead_elements}))
        return result

    def split(body):
        result = []
        for ins in body:
            loads = [i for i in _walk(ins.body) if i.op == 'arm_packed_load'
                     and not i.attrs.get('splat') and len(i.args) == 5]
            if (ins.op == 'for' and ins.attrs['extent'] == extent and loads
                    and not any(i.op == 'for' for i in _walk(ins.body))):
                changed = insert(ins.body)
                if not any(i.op == 'arm_stream_prefetch' for i in _walk(changed)):
                    result.append(ins)
                    continue
                # Clone SSA definitions and shift the suffix's local induction
                # variable, so hints never address the suffix's future rows.
                tail = clone_region(l, [ins])[0]
                local = l.value('i64')
                prefix = []
                start = l.const(prefix, window.prefix_iterations)
                prefix.append(Instruction('add', tail.attrs['iv'], (local, start)))
                result.append(replace(ins, attrs={**ins.attrs, 'extent': window.prefix_iterations}, body=changed))
                result.append(replace(tail, attrs={**tail.attrs, 'iv': local, 'extent': ahead},
                                      body=prefix + tail.body))
            else:
                result.append(replace(ins, body=split(ins.body)) if ins.body else ins)
        return result

    return replace(program, body=split(program.body))


def emit_c(emitter, ins, depth):
    packed, direct, use_direct, coordinate = [v.name for v in ins.args]
    base = (f'({use_direct} ? (const float *)arg_input_{ins.attrs["input"]} + {direct}'
            f' : (const float *)workspace + {packed})')
    address = f'({base} + {coordinate} + {ins.attrs["ahead"]})'
    emitter.lines.append('  ' * depth + f'__builtin_prefetch({address}, 0, 2);')


def emit_llvm(emitter, ins):
    packed, direct, use_direct, coordinate = [emitter.values[v.name] for v in ins.args]
    source = emitter.pointer('inputs', ins.attrs['input'])
    source = emitter.temp(f'getelementptr float, ptr {source}, i64 {direct}')
    scratch = emitter.temp(f'getelementptr float, ptr %workspace, i64 {packed}')
    base = emitter.temp(f'select i1 {use_direct}, ptr {source}, ptr {scratch}')
    offset = emitter.temp(f'add i64 {coordinate}, {ins.attrs["ahead"]}')
    address = emitter.temp(f'getelementptr float, ptr {base}, i64 {offset}')
    emitter.emit_line(emitter.intrinsic('llvm.prefetch.p0', 'void',
        ['ptr', 'i32 immarg', 'i32 immarg', 'i32 immarg'], [address, '0', '2', '1']))
