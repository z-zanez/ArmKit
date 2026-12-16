"""Interleave independent ordered reductions over adjacent buffer segments."""
from dataclasses import dataclass
from math import isfinite

from .control_flow import regions
from .range_fold import analyze, state, value


@dataclass(frozen=True)
class SegmentPair:
    offsets: int
    buffers: tuple
    initial: tuple
    expression: tuple
    extent: int
    dtype: str
    lanes: int
    vectors_per_batch: int


def plan_segments(kernel, grid, metadata):
    if len(grid) != 1 or not 2 <= grid[0] < 2**31 - 1 or len(kernel.outputs) != 1:
        return None
    root = value(kernel.outputs[0])
    if (root.op != 'while_result' or root.shape or root.dtype.value not in ('f32', 'f64')
            or metadata['schedule']['matrix_engine'] != 'sve' or metadata['abi'] != 2):
        return None
    fold = analyze(root, *(region for _, region in regions(root)))
    if fold is None or root.attr('output_index') != fold.accumulator:
        return None
    safe = {'after', 'memory_read', 'memory_token', 'memory_anchor', 'while_result',
            'buffer_input', 'input', 'constant', 'add', 'sub', 'cast'}
    for n in kernel.nodes:
        if n.op not in safe:
            return None
        if n.op == 'while_result' and (n.args != root.args or any(
                n.attr(k) != root.attr(k) for k in ('condition', 'body', 'state_count'))):
            return None
    coord = next((n for n in kernel.inputs if n.attr('name') == '_aks_grid_id_0'), None)
    buffers = [n for n in kernel.inputs if n is not coord]
    if any(n.op != 'buffer_input' or len(n.shape) != 1 or type(n.shape[0]) != int
           or n.dtype.value not in ('i32', 'f32', 'f64') for n in buffers):
        return None
    slots = {n: i for i, n in enumerate(buffers)}
    captures = root.args[root.attr('state_count'):]
    start = value(root.args[fold.cursor])
    end = value(captures[int(fold.limit.removeprefix('capture_'))])
    if (start.op != 'memory_read' or end.op != 'memory_read' or len(start.args) != 3
            or len(end.args) != 3 or start.args[1] is not end.args[1]
            or start.args[1] not in slots or start.dtype.value != 'i32'
            or start.args[1].shape[0] <= grid[0] or value(start.args[2]) is not coord):
        return None
    following = value(end.args[2])
    if (following.op != 'add' or value(following.args[0]) is not coord
            or value(following.args[1]).op != 'constant' or value(following.args[1]).attr('value') != 1):
        return None
    reads = {start, end}
    initial = value(root.args[fold.accumulator])
    if initial.op == 'constant' and isfinite(initial.attr('value')):
        init = ('constant', initial.attr('value'))
    elif initial.op == 'memory_read' and len(initial.args) == 3 and initial.args[1] in slots and (
            value(initial.args[2]) is coord and initial.args[1].shape[0] >= grid[0]):
        reads.add(initial)
        init = ('row', slots[initial.args[1]])
    elif initial.op == 'cast' and value(initial.args[0]).op == 'sub' and all(
            value(n) is start for n in value(initial.args[0]).args):
        init = ('constant', 0)
    else:
        return None
    if reads != {n for n in kernel.nodes if n.op == 'memory_read'}:
        return None
    direct = []

    def expr(n):
        n = value(n)
        if n.op == 'constant':
            return ('constant', n.attr('value')) if isfinite(n.attr('value')) else None
        if n.op == 'memory_read':
            def slot(read):
                name = read.args[1].attr('name')
                if not name.startswith('capture_'):
                    return None
                return slots.get(captures[int(name[8:])])
            src = slot(n)
            index = value(n.args[2])
            if src is None:
                return None
            if state(index) == fold.cursor:
                direct.append(buffers[src].shape[0])
                return ('load', src)
            if index.op != 'memory_read' or state(value(index.args[2])) != fold.cursor:
                return None
            key = slot(index)
            if key is None or not 0 < buffers[src].shape[0] <= 2**31:
                return None
            direct.append(buffers[key].shape[0])
            return ('gather', src, key)
        args = tuple(expr(arg) for arg in n.args)
        return (n.op, *args) if None not in args else None

    term = expr(fold.expression)
    bits = metadata.get('target', {}).get('sve_bits')
    if term is None or not direct or not bits:
        return None
    lanes = bits // int(root.dtype.value[1:])
    # Use the mean available segment extent to amortize a bounds check across
    # complete vectors. Two live row streams limit the useful unroll budget.
    batch = max(1, min(3, min(direct) // grid[0] // lanes))
    return SegmentPair(slots[start.args[1]], tuple((n.dtype.value, n.shape[0]) for n in buffers),
                       init, term, min(direct), root.dtype.value, lanes, batch)


_CTYPE = {'f32': 'float', 'f64': 'double', 'i32': 'int32_t'}
SAMPLE_PAIRS = 8
SAMPLE_MIN_ROWS = 4 * SAMPLE_PAIRS
SAMPLE_MIN_MATCHES = SAMPLE_PAIRS // 2


def indexed_bounds(plan):
    """A key shared by several indexed reads has to satisfy their tightest extent."""
    bounds = {}
    def visit(x):
        if x[0] == 'gather':
            _, slot, key = x
            count = plan.buffers[slot][1]
            bounds[key] = min(bounds.get(key, count), count)
        elif x[0] in {'add', 'sub', 'mul'}:
            for arg in x[1:]:
                visit(arg)
    visit(plan.expression)
    return bounds


def c_setup(plan, rows):
    width = int(plan.dtype[1:]) // 8
    lines = [f'  {_CTYPE[plan.dtype]} *y = outputs[0];',
             f'  int paired = y && !((uintptr_t)y % {width}) && strides;']
    for i, (dtype, count) in enumerate(plan.buffers):
        ty = _CTYPE[dtype]
        lines += [f'  const {ty} *b{i} = inputs[{i}];',
                  f'  paired = paired && b{i} && !((uintptr_t)b{i} % sizeof({ty})) && strides[{i}] == 1',
                  f'      && ((uintptr_t)y >= (uintptr_t)b{i} ?',
                  f'          (uintptr_t)y - (uintptr_t)b{i} >= {count}ULL * sizeof({ty}) :',
                  f'          (uintptr_t)b{i} - (uintptr_t)y >= {rows}ULL * sizeof(*y));']
    # Avoid entering a per-segment slow path throughout an irregular range.
    # Sample only offset metadata. Each pair is still checked at execution.
    o = f'b{plan.offsets}'
    lines.extend([f'  if (paired && end-begin >= {SAMPLE_MIN_ROWS}) {{',
                  '    unsigned matches=0;',
                  f'    for (unsigned i=0; i<{SAMPLE_PAIRS}; ++i) {{',
                  f'      uint64_t at=begin + (end-begin-2)*i/{SAMPLE_PAIRS-1};',
                  f'      int64_t left={o}[at], mid={o}[at+1], right={o}[at+2];',
                  '      matches += mid > left && right-mid == mid-left;',
                  '    }', f'    paired = matches >= {SAMPLE_MIN_MATCHES};', '  }'])
    return lines


def c_pair(plan, cancellable):
    bits = plan.dtype[1:]
    ty = _CTYPE[plan.dtype]
    lanes = plan.lanes
    def literal(v):
        return float(v).hex() + ('f' if bits == '32' else '')

    def step(vector, *offsets):
        lines, guards, terms = [], [], []
        bounds = indexed_bounds(plan)
        for offset, row in ((off,r) for off in offsets for r in (0,1)):
            index = f'd{row} + j + {offset}'
            stem = f'r{row}_{offset}'
            for key, size in bounds.items():
                keyname = f'k{stem}_{key}'
                load = 'svld1sw_s64' if bits == '64' else 'svld1_s32'
                lines.append(f'svint{bits}_t {keyname} = {load}(pg, b{key} + {index});' if vector else
                             f'uint32_t {keyname} = (uint32_t)b{key}[{index}];')
                guards.append(f'svcmpge_n_u{bits}(pg, svreinterpret_u{bits}_s{bits}({keyname}), {size}U)'
                              if vector else f'{keyname} >= {size}U')
            seen = {}
            def emit(expr):
                if expr in seen:
                    return seen[expr]
                op, *args = expr
                if op == 'constant':
                    result = literal(args[0])
                    return f'svdup_n_f{bits}({result})' if vector else result
                name = f't{stem}_{len(seen)}'
                if op == 'load':
                    ptr = f'b{args[0]}'
                    code = f'svld1_f{bits}(pg, {ptr} + {index})' if vector else f'{ptr}[{index}]'
                elif op == 'gather':
                    src, key = args
                    keyname = f'k{stem}_{key}'
                    code = (f'svld1_gather_s{bits}index_f{bits}(pg, b{src}, {keyname})' if vector
                            else f'b{src}[{keyname}]')
                else:
                    left, right = (emit(arg) for arg in args)
                    name = f't{stem}_{len(seen)}'
                    symbol = {'add': '+', 'sub': '-', 'mul': '*'}[op]
                    code = f'sv{op}_f{bits}_x(pg, {left}, {right})' if vector else f'({left} {symbol} {right})'
                seen[expr] = name
                target = lines if op == 'load' else terms
                target.append(f'{"svfloat"+bits+"_t" if vector else ty} {name} = {code};')
                return name
            result = emit(plan.expression)
            terms.append(f'z{row} = svadda_f{bits}(pg, z{row}, {result});' if vector else f'z{row} += {result};')
        if guards:
            if vector:
                lines.append(f'svbool_t bad = {guards[0]};')
                lines.extend(f'bad = svorr_b_z(pg, bad, {g});' for g in guards[1:])
                lines.append('if (svptest_any(pg, bad)) goto individual;')
            else:
                lines.append('if ('+' || '.join(guards)+') goto individual;')
        return ['{', *lines, *terms, '}']

    starts = [literal(plan.initial[1]) if plan.initial[0] == 'constant'
              else f'b{plan.initial[1]}[p + {r}]' for r in (0, 1)]
    off = f'b{plan.offsets}'
    batch = plan.vectors_per_batch
    vector_loop = []
    if batch > 1:
        vector_loop += [f'        for (; len-j >= {batch*lanes}; j += {batch*lanes}) {{',
                        *step(True, *range(0, batch*lanes, lanes)), '        }']
    vector_loop += [f'        for (; len-j >= {lanes}; j += {lanes}) {{', *step(True, 0), '        }']
    return ['    if (paired && end-p >= 2) {',
            f'      int64_t d0={off}[p], d1={off}[p+1], stop={off}[p+2], len=d1-d0;',
            f'      if (d0 >= 0 && len > 0 && stop-d1 == len && stop <= {plan.extent}LL) {{',
            f'        {ty} z0={starts[0]}, z1={starts[1]};',
            f'        const svbool_t pg=svptrue_b{bits}();',
            '        int64_t j=0;',
            *vector_loop,
            '        for (; j<len; ++j) {', *step(False, 0), '        }',
            '        y[p++] = z0;',
            *(['        if (stopped(ctx)) { *completed = p-begin; return 0; }'] if cancellable else []),
            '        y[p] = z1;', '        continue;', '      }', '    }', 'individual: ;']


def c_host_range(plan, rows):
    # Keep the ordinary range loop intact. A layout mismatch can dispatch the
    # entire range once, and an irregular row can reuse the same scalar entry.
    fallback = 'aks_worker_range_impl(inputs,outputs,strides,workspace,'
    return ['static int aks_interleaved_range(void **inputs, void **outputs, const int64_t *strides,',
            '                                 void *workspace, uint64_t begin, uint64_t end) {',
            f'  if (end > {rows}ULL || begin >= end || !inputs || !outputs)',
            f'    return {fallback}begin,end);',
            *c_setup(plan, rows),
            f'  if (!paired) return {fallback}begin,end);',
            '  for (uint64_t p=begin; p<end; ++p) {',
            *c_pair(plan, False),
            f'    int rc = {fallback}p,p+1);', '    if (rc) return rc;',
            '  }', '  return 0;', '}']
