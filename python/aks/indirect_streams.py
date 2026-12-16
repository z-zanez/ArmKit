"""Bounded read-ahead for multiple streams reached through a locally ordered index."""
from dataclasses import dataclass

from .atomic_memory import buffer_ref
from .reference_memory import DTYPES


@dataclass(frozen=True)
class ReadAhead:
    position: object
    key: object
    streams: tuple
    width: int
    limit: int

    @property
    def line(self):
        return 64 // self.width

    @property
    def ahead(self):
        return 8 * self.line


def loop_hints(body, buffers, cache):
    constants, origins, groups = {}, {}, {}
    for ins in body:
        args = ins.args
        if ins.op == 'constant':
            constants[ins.result] = ins.attrs['value']
        elif ins.op == 'cast' and args[0] in origins and ins.result.dtype == 'i64':
            origins[ins.result] = origins[args[0]]
        elif ins.op == 'add' and ins.result.dtype in ('i32', 'i64'):
            for source, bias in (args, args[::-1]):
                offset = constants.get(bias)
                if source in origins and type(offset) is int and offset >= 0:
                    key, position, previous = origins[source]
                    origins[ins.result] = key, position, previous + offset
                    break
        elif ins.op == 'reference_read' and 'input' in ins.attrs:
            if ins.result.dtype == 'i32' and args[0] not in origins:
                origins[ins.result] = ins.result, args[0], 0
            elif args[0] in origins and ins.result.dtype in ('f64', 'f32', 'f16', 'bf16'):
                key, position, offset = origins[args[0]]
                ref = buffer_ref(ins)
                dtype = buffers[ref].dtype
                group = groups.setdefault((key, position, DTYPES[dtype]), {})
                group[ref, offset] = ins
    result = {}
    for (key, position, width), streams in groups.items():
        refs = {ref for ref, offset in streams}
        if len(refs) < 3 or sum(buffers[ref].count * width for ref in refs) <= cache // 2:
            continue
        limit = min(buffers[ref].count - offset for ref, offset in streams)
        hint = ReadAhead(position, key, tuple((r.slot, offset) for r, offset in streams), width, limit)
        if limit > hint.ahead:
            last = next(ins for ins in reversed(body) if any(ins is read for read in streams.values()))
            result[id(last)] = hint
    return result


def plan(program, buffers):
    resources = program.execution_resources
    if (len(buffers) < 4 or not resources or not resources.cache_bytes
            or not resources.target.triple.startswith('aarch64')):
        return {}
    def visit(body):
        for ins in body:
            if ins.op == 'for' and ins.attrs.get('unroll_count'):
                yield from loop_hints(ins.body, buffers, resources.cache_bytes).items()
            if ins.body:
                yield from visit(ins.body)
    return dict(visit(program.body))


def emit_c(e, hint, depth):
    position, key = hint.position.name, hint.key.name
    pad = '  ' * depth
    # The cursor was bounds-checked by its real index load. Test locality on
    # sampled cache lines so globally shuffled indices do not pull unrelated data.
    e.lines.append(f'{pad}if (((uint64_t){position} & {hint.line-1}) == 0 && '
                   f'(uint64_t){position} < {hint.limit-hint.ahead}ULL && '
                   f'((uint64_t)(int64_t){key} - (uint64_t){position} + {2*hint.ahead}ULL) <= {4*hint.ahead}ULL) {{')
    for slot, offset in hint.streams:
        e.lines.append(f'{pad}  __builtin_prefetch((const uint8_t*)arg_input_{slot} + '
                       f'((uint64_t){position}+{offset+hint.ahead}ULL)*{hint.width}ULL, 0, 2);')
    e.lines.append(pad+'}')


def emit_llvm(e, hint):
    position, key = e.values[hint.position.name], e.values[hint.key.name]
    low = e.temp(f'and i64 {position}, {hint.line-1}')
    aligned = e.temp(f'icmp eq i64 {low}, 0')
    inside = e.temp(f'icmp ult i64 {position}, {hint.limit-hint.ahead}')
    delta = e.temp(f'sext i32 {key} to i64')
    delta = e.temp(f'sub i64 {delta}, {position}')
    delta = e.temp(f'add i64 {delta}, {2*hint.ahead}')
    nearby = e.temp(f'icmp ule i64 {delta}, {4*hint.ahead}')
    valid = e.temp(f'and i1 {aligned}, {inside}')
    valid = e.temp(f'and i1 {valid}, {nearby}')
    taken, done = e.name(), e.name()
    e.emit_line(f'br i1 {valid}, label %{taken}, label %{done}')
    e.label(taken)
    e.declarations.add('declare void @llvm.prefetch.p0(ptr, i32 immarg, i32 immarg, i32 immarg)')
    for slot, offset in hint.streams:
        addr = e.temp(f'add i64 {position}, {offset+hint.ahead}')
        base = e.pointer('inputs', slot)
        ptr = e.temp(f'getelementptr i{hint.width*8}, ptr {base}, i64 {addr}')
        e.emit_line(f'call void @llvm.prefetch.p0(ptr {ptr}, i32 0, i32 2, i32 1)')
    e.emit_line(f'br label %{done}')
    e.label(done)
