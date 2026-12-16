"""Feed ordered FMOPA from row-contiguous inputs and widening expressions."""
from dataclasses import replace
from math import prod

from .ir import Kernel
from .lowering import Instruction
from .schedule import Schedule
from .segmented import repeated_chunk_view


_VIEWS = {'input', 'constant', 'arange', 'index', 'transpose', 'reshape', 'broadcast_to'}
_VALUES = {'cast', 'add', 'sub', 'mul', 'bit_and', 'bit_or', 'bit_xor',
           'shift_left', 'shift_right', 'modulo', 'floor_div'}
_TYPES = {'i8', 'u8', 'i32', 'f16', 'bf16', 'f32'}


def _output_operands(kernel):
    if len(kernel.outputs) != 1:
        return None
    output = kernel.outputs[0]
    if output.op == 'matmul':
        return output, ()
    if output.op not in {'add', 'sub', 'mul'} or len(output.shape) != 2:
        return None
    # Only pointwise consumers at the original output coordinates can use
    # the accumulator directly. Other reads of the product need materialization.
    products, columns, seen, pending = set(), [], set(), [output]
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.op == 'matmul':
            products.add(node)
        elif node.op in {'add', 'sub', 'mul'} and node.dtype.value == 'f32':
            pending.extend(node.args)
        elif node.op == 'input' and node.dtype.value == 'f32' and node.shape in {
                (), (1,), (1, 1), (output.shape[1],), (1, output.shape[1])}:
            columns.append(node)
        elif node.op != 'constant':
            return None
    if len(products) == 1:
        dot = products.pop()
        if dot.shape == output.shape:
            return dot, tuple(columns)
    return None


def schedule_for(kernel, target):
    operands = _output_operands(kernel)
    if operands is None:
        return None
    dot, columns = operands
    left, right = dot.args
    if (len(dot.shape) != 2 or any(len(x.shape) != 2 for x in dot.args)
            or dot.dtype.value != 'f32' or any(x.dtype.value != 'f32' for x in dot.args)
            or right.op != 'transpose' or right.attr('axes') != (1, 0)
            or not target.sve_bits or not target.sme_bits
            or not {'sme', 'sme-f32f32', 'sve', 'sve2'} <= set(target.features)):
        return None
    m, n = dot.shape
    k = left.shape[-1]
    lanes = target.sme_bits // 32
    width = 2 * lanes
    if (any(type(dim) is not int or dim <= 0 for dim in (m, n, k))
            or k < target.sve_bits // 32 or max(m, width) * k >= 2**31):
        return None
    row_panels = _use_row_panels(m, n, width)
    if row_panels:
        if (n + lanes) * k + len(columns) * n >= 2 * n * k:
            return None
    elif (m + width) * k + len(columns) * width >= n * k:
        return None
    if (not row_panels and m <= lanes and k >= lanes and kernel.outputs == (dot,)
            and left.op == 'input' and right.args[0].op == 'input'):
        return Schedule(matrix_engine='sme', tile=(lanes, width, 1))
    rhs = Kernel('operand', right.args[0]).nodes
    leaves = [node for node in rhs if node.op == 'input']
    if (any(type(dim) is not int for node in leaves for dim in node.shape)
            or sum(prod(node.shape) * node.dtype.itemsize for node in leaves) >= n * k * 4):
        return None
    if (not any(node.op == 'input' and node.dtype.itemsize < 4 for node in rhs)
            or not any(node.op in _VALUES - {'cast'} for node in rhs)):
        return None
    for node in kernel.nodes:
        if node is dot:
            continue
        if node.op == 'take':
            if repeated_chunk_view(*node.args, node.attr('axis')) is not None:
                continue
        if (node.op not in _VIEWS | _VALUES or node.dtype.value not in _TYPES
                or node.op in _VALUES and node.dtype.value not in {'f32', 'i32'}):
            return None
        # Scalar and vector exceptional integer division must not move across
        # an evaluation boundary. Literal positive divisors are total.
        if node.op in {'floor_div', 'modulo'} and (node.args[1].op != 'constant'
                or node.args[1].shape or node.args[1].attr('value') <= 0):
            return None
    return Schedule(matrix_engine='sme', tile=(lanes, width, 1))


def _byte_factors(rhs):
    """Prove that the integer factor of a row-scaled product fits a signed byte."""
    if rhs.op != 'mul' or rhs.dtype.value != 'f32' or len(rhs.shape) != 2:
        return None
    value, scale = rhs.args
    if (scale.shape != (rhs.shape[0], 1) or value.shape != rhs.shape
            or scale.op not in ('input', 'reshape')):
        return None
    if value.op == 'cast' and value.args[0].op == 'input' and value.args[0].dtype.value == 'i8':
        return value.args[0].cast('i32'), scale
    if value.op != 'sub':
        return None
    cast, bias = value.args
    if cast.op != 'cast' or bias.op != 'constant' or bias.shape:
        return None
    field = cast.args[0]
    if (field.op != 'bit_and' or field.dtype.value != 'i32'
            or field.args[1].op != 'constant' or field.args[1].shape):
        return None
    mask = field.args[1].attr('value')
    shift = bias.attr('value')
    if 0 <= mask <= 255 and 0 < shift <= 128 and int(shift) == shift and mask - shift <= 127:
        return field - int(shift), scale
    return None


def _repeated_scale(view):
    if view.op != 'reshape' or view.args[0].op != 'broadcast_to':
        return None
    spread = view.args[0]
    if len(spread.shape) != 3:
        return None
    rows, groups, span = spread.shape
    lane = spread.args[0]
    if (view.shape != (rows, groups * span) or lane.op != 'reshape'
            or lane.shape != (rows, groups, 1) or lane.args[0].shape != (rows, groups)):
        return None
    return lane.args[0], span


def _group_bytes(rhs):
    """Separate signed-byte codes from factors that repeat across K."""
    if len(rhs.shape) != 2 or rhs.dtype.value != 'f32':
        return None
    if rhs.op == 'sub' and rhs.args[0].op == 'mul':
        data, scale = rhs.args[0].args
        bias = rhs.args[1]
        if data.op != 'cast' or data.shape != rhs.shape or scale.shape != rhs.shape or bias.shape != rhs.shape:
            return None
        field = data.args[0]
        if (field.op != 'bit_and' or field.dtype.value != 'i32' or field.args[1].op != 'constant'
                or field.args[1].shape or not 0 <= field.args[1].attr('value') <= 127):
            return None
        gain, offset = _repeated_scale(scale), _repeated_scale(bias)
        if (gain and offset and gain[1] == offset[1] and gain[1] % 4 == 0
                and all(x.op == 'cast' and x.args[0].op == 'input' for x in (gain[0], offset[0]))):
            return field, gain[0], gain[1], offset[0]
        return None
    if rhs.op != 'reshape' or rhs.args[0].op != 'mul':
        return None
    product = rhs.args[0]
    if len(product.shape) != 3 or product.shape[0] != rhs.shape[0]:
        return None
    n, groups, span = product.shape
    if groups <= 1 or span % 4:
        return None
    for value, scale in (product.args, product.args[::-1]):
        if (value.shape != product.shape or value.op != 'cast' or value.args[0].dtype.value != 'i8'
                or value.args[0].op != 'reshape' or value.args[0].args[0].op != 'input'
                or scale.shape != (n, groups, 1) or scale.op != 'reshape'):
            continue
        x = value.args[0].args[0]
        factor = scale.args[0]
        if (x.shape == rhs.shape and factor.shape == (n, groups) and factor.op == 'cast'
                and factor.args[0].op == 'input'):
            return x.cast('i32'), factor, span, None
    return None


def _expand_byte(d, body, pg, index, scale):
    x = d.emit(body, 'arm_workspace_load_i32', 'vi32', pg, index, storage='i8', splat=False)
    value = d.emit(body, 'arm_cast', 'vf32', pg, x, source='i32', target='f32')
    return d.emit(body, 'arm_mul', 'vf32', pg, value, scale)


def _retention_inputs(kernel, schedule, target, cache_bytes):
    """Retain RHS panels when the active working set fits private cache."""
    if not cache_bytes or schedule != schedule_for(kernel, target):
        return ()
    dot, sides = _output_operands(kernel)
    left, transposed = dot.args
    m, n = dot.shape
    height, width, _ = schedule.tile
    if not (1 <= m <= height and n % width == 0):
        return ()
    rhs = Kernel('operand', transposed.args[0])
    k = left.shape[1]
    if n * k >= 2**31:
        return ()
    size = lambda node: prod(node.shape) * node.dtype.itemsize
    source = sum(map(size, rhs.inputs))
    grouped = _group_bytes(transposed.args[0]) if m == 1 else None
    if grouped:
        # Four vector chains share one group of factors. Keep the hot panel
        # and the input row cache-local, and bound the entire replay allocation.
        fields = 1 + int(grouped[3] is not None)
        row_bytes = k + 4 * fields * (k // grouped[2])
        fixed = 2 * size(left) + size(dot) + sum(map(size, sides))
        if (n % (2 * width) or row_bytes > 2 * k or 2 * width * row_bytes + fixed > cache_bytes
                or n * row_bytes + 2 * source + fixed > cache_bytes * width):
            return ()
        return tuple(kernel.inputs.index(v) for v in rhs.inputs)
    compact = _byte_factors(transposed.args[0])
    if not compact and not any(v.op in ('shift_left', 'shift_right') for v in rhs.nodes):
        return ()
    packed = n * k + 4 * n if compact else 4 * n * k
    live = packed + 2 * source + 2 * size(left) + size(dot) + sum(map(size, sides))
    if not compact and source * 4 > packed:
        return ()
    # With a single widened input row, each decoded panel is consumed once.
    # Only stream highly compressed fields: scanning the original bytes and
    # snapshot may add at most a third of the decoded traffic. Cap the whole
    # working set as well as the actively reused input and four vector bands.
    stream = (m == 1 and left.op == 'cast' and left.args[0].op == 'input'
              and left.args[0].dtype.value in ('bf16', 'f16') and not compact and n % (2 * width) == 0
              and 2 * source <= packed // 3
              and 2 * width * k * 4 + 2 * size(left) + size(dot) <= cache_bytes
              and live <= cache_bytes * width)
    if stream:
        return tuple(kernel.inputs.index(v) for v in rhs.inputs)
    if left.op != 'input':
        return ()
    # For byte panels the input and copy are streamed once for validation.
    # The following product reads the transposed panel and the row scales.
    if live > cache_bytes and not (compact and m > 1 and live - source <= cache_bytes
                                   and 2 * source <= cache_bytes):
        return ()
    return tuple(kernel.inputs.index(v) for v in rhs.inputs)


def _panel_workspace(size):
    """Bound THP padding for large repeatedly streamed private panels."""
    import mmap
    from pathlib import Path
    import numpy as np

    try:
        page = int(Path('/sys/kernel/mm/transparent_hugepage/hpage_pmd_size').read_text())
    except (OSError, ValueError):
        return None
    # Do not allocate a whole large page for a small panel. The second page
    # provides enough space to find a single aligned page in the mapping.
    if not 0 < size <= page <= 4 * size:
        return None
    try:
        raw = mmap.mmap(-1, page * 2, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    except OSError:
        return None
    data = np.frombuffer(raw, dtype=np.uint8)
    start = -data.ctypes.data % page
    return data[start:start + size]


def bind_retained(call, compiler, schedule):
    """Specialize a retained call only. Raw entry points keep stateless semantics."""
    from .buffer_guard import prepare_native_serial_dispatch
    from .cache_locality import private_l2_bytes
    from .compilation_reuse import arm_emitter
    from .runtime import Compiler, Executable
    from .target import Target
    if not isinstance(compiler, Compiler) or not isinstance(call.executable, Executable):
        return
    kernel = call.executable.kernel
    if not any(v.op in ('shift_left', 'shift_right') or v.op == 'cast' and v.args[0].dtype.value == 'i8'
               for v in kernel.nodes):
        return
    from .block_policy import DEFAULT_POLICY
    if schedule._block_policy not in (None, DEFAULT_POLICY):
        return
    schedule = replace(schedule, _block_policy=None, _block_automatic=False)
    target = Target.host()
    indices = _retention_inputs(kernel, schedule, target, private_l2_bytes(target))
    if not indices or not all(call.inputs[i].flags.c_contiguous for i in indices):
        return
    group = _group_bytes(_output_operands(kernel)[0].args[1].args[0])
    inline = _inline_codes(group, target, kernel.outputs[0].shape[0])
    if inline:
        indices = (kernel.inputs.index(group[1].args[0]),)
    dependencies = tuple(a if i in indices else None for i, a in enumerate(call.inputs))
    base = call.executable.metadata['metadata']
    backend = base['backend']
    program = lower(kernel, schedule, target, retain_rhs=True)
    source = arm_emitter(backend, 'sme').emit(program)
    metadata = compiler._source_metadata(program, backend, target, source, kernel=kernel)
    # Single-row FMLA can omit the matrix feature used by the raw path.
    expected = metadata['target']
    if (any(expected.get(key) != base['target'].get(key) for key in ('sve_bits', 'sme_bits'))
            or not set(expected['features']).issubset(base['target']['features'])):
        return
    library, saved = compiler._build_artifact(source, backend, metadata)
    executable = Executable(kernel, library, saved)
    inputs = {v.attr('name'): a for v, a in zip(kernel.inputs, call.inputs)}
    workspace = _panel_workspace(executable.workspace_bytes) if kernel.outputs[0].shape[0] == 1 else None
    private = executable.prepare(outputs=call.outputs, workspace=workspace, **inputs)
    if inline:
        # The first lookahead reads the snapshot before filling the next panel.
        private.workspace.fill(0)
    call._validate()
    # Ordinary JIT launches patch these tables when the caller replaces an
    # array. The validity check and both matrix operands must see the same table.
    private._inputs, private._outputs = call._inputs, call._outputs
    call._native_dispatch = prepare_native_serial_dispatch(compiler, private, dependencies=dependencies)


def _use_row_panels(m, n, width):
    return m >= n >= width


def _tile_span(d, body, index, tile, extent):
    start = d.binary(body, 'mul', index, d.const(body, tile))
    count = d.minimum(body, d.const(body, tile), d.binary(body, 'sub', d.const(body, extent), start))
    return start, count


def _loop(iv, extent, body):
    return Instruction('for', attrs={'iv': iv, 'extent': extent}, body=body)


def _pack_width(source, lanes):
    """Keep an aligned broadcast live across a bounded set of vector stores."""
    k = source.shape[-1]
    widths = []
    for node in Kernel('operand', source).nodes:
        if node.op == 'take' and node.attr('axis') == len(node.shape) - 1:
            mapped = repeated_chunk_view(*node.args, node.attr('axis'))
            if mapped is not None and node.shape[-1] == k:
                repeat, span = mapped.args[0].shape[-2:]
                if span % lanes == 0 and span * repeat <= 2 * lanes:
                    widths.append(span * repeat)
        if node.op != 'reshape' or node.shape[-1:] != (k,):
            continue
        expanded = node.args[0]
        if (expanded.op == 'broadcast_to' and expanded.shape[-1:] == (2,)
                and len(expanded.shape) >= 2 and expanded.args[0].shape[-1:] == (1,)
                and node.shape[-1] == 2 * expanded.shape[-2] and k % (2 * lanes) == 0):
            # Both halves of a widened load must belong to the same K panel.
            widths.append(2 * lanes)
        if not expanded.shape or expanded.op not in {'broadcast_to', 'mul', 'add', 'sub'}:
            continue
        if not any(arg.shape[-1:] == (1,) and len(arg.shape) > 1 for arg in expanded.args):
            continue
        period = expanded.shape[-1]
        if lanes < period <= 4 * lanes and period % lanes == 0 and k % period == 0:
            widths.append(period)
    return max(widths, default=lanes)


def _zip_rows(d, source, k, height, base):
    """Transpose a short complete band in registers, then store consecutive vectors."""
    chunk, body = d.value('i64'), []
    col = d.binary(body, 'mul', chunk, d.const(body, d.lanes))
    pg = d.emit(body, 'arm_full_predicate', 'vpred')
    rows = []
    for row in range(height):
        value = d.vector_expression(source, (d.const(body, row), col), 1, pg, body, {})
        rows.append(d.emit(body, 'arm_reinterpret_i32', 'vi32', value))
    # Pair opposite halves at each level so adjacent lanes enumerate input rows.
    half = height // 2
    for _ in range(height.bit_length() - 1):
        rows = [d.emit(body, 'arm_zip_i32', 'vi32', x, y, half=part)
                for x, y in zip(rows[:half], rows[half:]) for part in (0, 1)]
    start = d.binary(body, 'add', d.workspace_base(body, base, unit=4),
                     d.binary(body, 'mul', col, d.const(body, height)))
    for i, value in enumerate(rows):
        addr = d.binary(body, 'add', start, d.const(body, i * d.lanes))
        body.append(Instruction('arm_workspace_store_i32', args=(pg, addr, value)))
    return _loop(chunk, k // d.lanes, body)


def _pack(d, source, origin, count, k, stride, base, *, row_major=False, panel_offset=None, storage='f32'):
    """Keep contiguous K stores when the consumer transposes through ZA."""
    rows, chunks = [], []
    row, chunk = d.value('i64'), d.value('i64')
    absolute = d.binary(rows, 'add', origin, row)
    width = _pack_width(source, d.lanes)

    def store(body, col, pg, facts):
        value = d.vector_expression(source, (absolute, col), 1, pg, body, facts)
        major, pitch, minor = (row, k, col) if row_major else (col, stride, row)
        first = d.binary(body, 'add', d.binary(body, 'mul', major, d.const(body, pitch)), minor)
        if panel_offset is not None:
            first = d.binary(body, 'add', panel_offset, first)
        if row_major or stride == 1:
            offset = d.binary(body, 'add', d.workspace_base(body, base, unit=4), first)
            body.append(Instruction('arm_workspace_store', args=(pg, offset, value)))
        else:
            offsets = d.emit(body, 'arm_index_i32', 'vi32', d.cast(body, first, 'i32'),
                             d.const(body, stride, 'i32'))
            body.append(Instruction('arm_scatter_store', args=(pg, offsets, value),
                                    attrs={'workspace': base, '_workspace_base': base, 'storage': storage}))
    if k >= width:
        first_col = d.binary(chunks, 'mul', chunk, d.const(chunks, width))
        pg = d.emit(chunks, 'arm_predicate', 'vpred', d.const(chunks, d.lanes))
        facts = {}
        for offset in range(0, width, d.lanes):
            col = d.binary(chunks, 'add', first_col, d.const(chunks, offset)) if offset else first_col
            facts['full_chunk', col, pg] = (chunk, width, offset)
            store(chunks, col, pg, facts)
        rows.append(_loop(chunk, k // width, chunks))
    if k % width:
        col = d.const(rows, k - k % width)
        pg = d.emit(rows, 'arm_predicate', 'vpred', d.const(rows, k % width))
        store(rows, col, pg, {})
    return _loop(row, count, rows)


def _transpose_and_accumulate(d, rhs, col, count, k, a_base, m, pm, columns, *, staged=None):
    """Transpose each RHS fragment in spare ZA tiles next to the live sums."""
    blocks, products = [], []
    lanes = d.lanes
    block, inner = d.value('i64'), d.value('i64')
    first = d.binary(blocks, 'mul', block, d.const(blocks, lanes))
    depth = d.minimum(blocks, d.const(blocks, lanes),
                      d.binary(blocks, 'sub', d.const(blocks, k), first))
    pk = d.emit(blocks, 'arm_predicate', 'vpred', depth)
    current = d.binary(products, 'add', first, inner)
    a_offset = d.binary(products, 'add', d.workspace_base(products, a_base, unit=4),
                        d.binary(products, 'mul', current, d.const(products, m)))
    av = d.emit(products, 'arm_workspace_load', 'vf32', pm, a_offset, splat=False)
    for t, (local, pn) in enumerate(columns):
        j = d.value('i64')
        remaining = d.binary(blocks, 'sub', count, local)
        height = d.minimum(blocks, d.const(blocks, lanes), remaining)
        height = d.emit(blocks, 'select', 'i64',
                        d.binary(blocks, 'gt', height, d.const(blocks, 0), 'bool'),
                        height, d.const(blocks, 0))
        load = []
        scratch_tile = len(columns) + t
        if staged is None:
            row = d.binary(load, 'add', d.binary(load, 'add', col, local), j)
            offset = d.binary(load, 'mul', d.view_offset(rhs, (row, first), load), d.const(load, 4))
            values = d.emit(load, 'arm_source_words', 'vi32', pk, offset, input=d.inputs[rhs])
            write = 'arm_za_write_i32'
        else:
            row = d.binary(load, 'add', local, j)
            pos = d.binary(load, 'add', d.binary(load, 'mul', row, d.const(load, k)), first)
            offset = d.binary(load, 'add', d.workspace_base(load, staged, unit=4), pos)
            values = d.emit(load, 'arm_workspace_load', 'vf32', pk, offset, splat=False)
            write = 'arm_za_write'
        load.append(Instruction(write, args=(pk, j, values), attrs={'tile': scratch_tile}))
        fill = _loop(j, height, load)
        if staged is None:
            fill.attrs['unroll_count'] = 4
        blocks.append(fill)
        # Unroll the direct path. Keep the strided workspace fallback compact.
        bv = d.emit(products, 'arm_za_read_vertical_f32', 'vf32', pn, inner,
                    tile=scratch_tile, **({'inactive_lanes': 'unused'} if staged is None else {}))
        products.append(Instruction('arm_mopa', args=(pm, pn, av, bv), attrs={'tile': t}))
    consume = _loop(inner, depth, products)
    if staged is None:
        consume.attrs['unroll_count'] = 4
    blocks.append(consume)
    return _loop(block, (k + lanes - 1) // lanes, blocks)


def _separate_banks(source, full):
    """Move a pair of interleaves past lane-independent work to the ZA reader."""
    defs = {ins.result: ins for ins in source if ins.result is not None}
    writes = [ins.args[-1] for ins in source if ins.op == 'arm_za_write']
    swap = {}

    def aligned(x, y):
        if x == y and x == full:
            return True
        a, b = defs.get(x), defs.get(y)
        if not a or not b or a.op != b.op or x.dtype != y.dtype:
            return False
        if a.op == 'arm_zip_i32':
            if a.args != b.args or a.attrs != {'half': 0} or b.attrs != {'half': 1}:
                return False
            swap[x], swap[y] = a.args
            return True
        if x == y and a.op in ('arm_splat', 'arm_splat_i32', 'arm_broadcast_half'):
            return True
        if a.op not in ('arm_cast', 'arm_add', 'arm_mul', 'arm_sub', 'arm_splat',
                        'arm_splat_i32', 'constant', 'cast'):
            return False
        return (a.attrs == b.attrs and len(a.args) == len(b.args)
                and all(aligned(u, v) for u, v in zip(a.args, b.args)))

    if len(writes) != 2 or not aligned(*writes) or not swap:
        return None
    return [replace(ins, args=tuple(swap.get(v, v) for v in ins.args))
            for ins in source if ins.result not in swap]


def _vector_row(d, body, block, first, width, k, a, columns, full, streams, paired, whole):
    """Accumulate an ordered row in Z registers, leaving ZA for both transposes."""
    accs = tuple(d.value('vf32') for _ in columns)
    results = tuple(d.value('vf32') for _ in columns)
    initial = accs
    # The decoder's source pointers are dead by the time the transposed
    # block is consumed. Bound only the live state of the indexed products.
    unroll = min(16, d.lanes) if whole or streams <= 1 else 4
    stride = 2 if paired else 1
    # Indexed FMLA acts on every output lane. Use it only for complete
    # columns. One quadword supplies four ordered scalar factors.
    group = 4 // stride if whole and d.lanes % 4 == 0 else 1
    for fragment in range(0, width // d.lanes, stride):
        iv, steps = d.value('i64'), []
        partials = tuple(d.value('vf32') for _ in columns)
        updated = list(partials)
        index = d.binary(steps, 'mul', iv, d.const(steps, stride * group)) if paired or group > 1 else iv
        base = d.binary(steps, 'add', first, index)
        for part in range(stride * group):
            if not part or group == 1:
                offset = d.binary(steps, 'add', base, d.const(steps, fragment * d.lanes + part))
                offset = d.binary(steps, 'add', d.workspace_base(steps, a, unit=4), offset)
                av = d.emit(steps, 'arm_workspace_load', 'vf32', full, offset,
                            splat=group == 1, replicate_quad=group > 1)
                row = d.binary(steps, 'mul', iv, d.const(steps, group)) if group > 1 else iv
            elif part % stride == 0:
                row = d.binary(steps, 'add', row, d.const(steps, 1))
            for t, (_, pn) in enumerate(columns):
                bv = d.emit(steps, 'arm_za_read_vertical_f32', 'vf32', pn, row,
                            tile=(fragment + part % stride) * len(columns) + t, inactive_lanes='unused')
                updated[t] = d.emit(steps, 'arm_fma', 'vf32', pn, updated[t], av, bv,
                                    streaming=True, **({'lane': part} if group > 1 else {}))
        outputs = tuple(d.value('vf32') for _ in columns)
        body.append(Instruction('reduce_group', args=tuple(updated), attrs=dict(
            iv=iv, extent=d.lanes // group, accs=partials, results=outputs, initials=initial,
            unroll_count=max(1, unroll // group)), body=steps))
        initial = outputs
    loop = Instruction('reduce_group', args=initial, attrs=dict(
        iv=block, extent=k // width, accs=accs, results=results), body=body)
    # Restore the shared export interface after the last transpose.
    region = [loop]
    zero = d.const(region, 0)
    for t, (_, pn) in enumerate(columns):
        region.append(Instruction('arm_za_write', args=(pn, zero, results[t]), attrs={'tile': t}))
    return region


def _inline_codes(group, target, m):
    # A complete streaming byte vector must cover one nonstreaming vector too.
    return m == 1 and group is not None and group[3] is None and target.sve_bits == target.sme_bits


def _refresh_panel(d, panel, raw, snapshot, width, k, panel_offset, col, refresh, valid, pack):
    """Check the first panel here. Later panels inherit the prior reduction's comparison."""
    full = d.emit(panel, 'arm_full_predicate', 'vpred')
    pb = d.emit(panel, 'arm_predicate_bytes', 'vpred8', d.const(panel, width))
    flag = d.reserve_workspace(4, pinned=True)
    first = d.binary(panel, 'eq', col, d.const(panel, 0), 'bool')

    def addresses(body, iv):
        pos = d.binary(body, 'add', panel_offset, d.binary(body, 'mul', iv, d.const(body, width)))
        bits = d.emit(body, 'arm_byte_words', 'vi32', pb, pos, input=d.inputs[raw])
        word = d.binary(body, 'idiv', pos, d.const(body, 4))
        return bits, d.binary(body, 'add', d.workspace_base(body, snapshot, unit=4), word)

    head, compare = [], []
    ci, acc, checked = d.value('i64'), d.value('vi32'), d.value('vi32')
    zero = d.emit(head, 'arm_splat_i32', 'vi32', d.const(head, 0, 'i32'))
    bits, index = addresses(compare, ci)
    old = d.emit(compare, 'arm_workspace_load_i32', 'vi32', full, index, splat=False)
    diff = d.emit(compare, 'arm_integer_bit_xor', 'vi32', full, bits, old)
    update = d.emit(compare, 'arm_integer_bit_or', 'vi32', full, acc, diff)
    head.append(Instruction('reduce_group', args=(update,), attrs=dict(
        iv=ci, extent=k, accs=(acc,), results=(checked,), initials=(zero,), unroll_count=4), body=compare))
    ne = d.emit(head, 'arm_integer_ne', 'vpred', full, checked, zero)
    dirty = d.emit(head, 'arm_any', 'bool', ne)
    head.append(Instruction('workspace_store', args=(d.workspace_base(head, flag), d.cast(head, dirty, 'i32'))))
    panel.append(Instruction('if', args=(first,), body=head))
    pending = d.emit(panel, 'workspace_load', 'i32', d.workspace_base(panel, flag))
    dirty = d.binary(panel, 'ne', pending, d.const(panel, 0, 'i32'), 'bool')
    rebuild = d.emit(panel, 'logical_or', 'bool', refresh, dirty)
    copy, wi = [], d.value('i64')
    bits, index = addresses(copy, wi)
    copy.append(Instruction('arm_workspace_store_i32', args=(full, index, bits)))
    # The native guard reads the validity word before the loop. Record any
    # partial rebuild without invalidating later panels in the same call.
    reset = Instruction('workspace_store', args=(d.workspace_base(panel, valid), d.const(panel, 0, 'i32')))
    panel.append(Instruction('if', args=(rebuild,), body=[reset, _loop(wi, k, copy), pack]))
    return flag


def _lookahead(d, tile, products, result, pg, panel_offset, b, snapshot, raw, width, n, k, flag):
    """Compare four vectors per four K steps alongside the ordered floating-point sums."""
    # Clamp the last lookahead to an existing panel. Its flag is overwritten
    # by the first-panel check on the next invocation.
    next_at = d.binary(tile, 'add', panel_offset, d.const(tile, width * k))
    start_check = d.minimum(tile, next_at, d.const(tile, (n - width) * k))
    z = d.emit(tile, 'arm_splat_i32', 'vi32', d.const(tile, 0, 'i32'))
    initial = d.emit(tile, 'arm_splat', 'vf32', d.const(tile, 0.0, 'f32'))
    terms = products.body
    ci = products.attrs['iv']
    base = d.binary(terms, 'add', start_check, d.binary(terms, 'mul', ci, d.const(terms, 4 * width)))
    ahead = d.binary(terms, 'add', base, d.const(terms, 12 * width))
    ahead = d.minimum(terms, ahead, d.const(terms, n * k - 1))
    terms.append(Instruction('arm_hint_read', args=(ahead,), attrs=dict(input=d.inputs[raw], locality=0)))
    dest = d.binary(terms, 'add', d.workspace_base(terms, snapshot, unit=1), ahead)
    terms.append(Instruction('arm_hint_read', args=(dest,), attrs=dict(locality=0)))
    # The packed panel is followed by an equally large private snapshot.
    # Keep even the furthest prefetch within that allocation.
    pf = d.binary(terms, 'add', panel_offset, d.binary(terms, 'mul', ci, d.const(terms, 4 * width)))
    pf = d.binary(terms, 'add', pf, d.const(terms, min(16, n * k // width) * width))
    pf = d.binary(terms, 'add', d.workspace_base(terms, b, unit=1), pf)
    terms.append(Instruction('arm_hint_read', args=(pf,), attrs=dict(locality=0)))
    words_base = d.binary(tile, 'idiv', start_check, d.const(tile, 4))
    words_base = d.binary(tile, 'add', d.workspace_base(tile, snapshot, unit=4), words_base)
    current = d.binary(terms, 'add', words_base, d.binary(terms, 'mul', ci, d.const(terms, width)))
    pb = d.emit(terms, 'arm_predicate_bytes', 'vpred8', d.const(terms, width))
    diffs = []
    for idx in range(4):
        pos = d.binary(terms, 'add', base, d.const(terms, idx * width))
        bits = d.emit(terms, 'arm_byte_words', 'vi32', pb, pos, input=d.inputs[raw])
        index = d.binary(terms, 'add', current, d.const(terms, idx * (width // 4)))
        old = d.emit(terms, 'arm_workspace_load_i32', 'vi32', pg, index, splat=False)
        diffs.append(d.emit(terms, 'arm_integer_bit_xor', 'vi32', pg, bits, old))
    check_acc, out = d.value('vi32'), d.value('vi32')
    while len(diffs) > 1:
        diffs = [d.emit(terms, 'arm_integer_bit_or', 'vi32', pg, x, y) for x, y in zip(diffs[::2], diffs[1::2])]
    change = d.emit(terms, 'arm_integer_bit_or', 'vi32', pg, check_acc, diffs[0])
    attrs = dict(products.attrs, accs=products.attrs['accs'] + (check_acc,),
                 results=result + (out,), initials=(initial,) * len(result) + (z,))
    tile.append(replace(products, args=products.args + (change,), attrs=attrs))
    ne = d.emit(tile, 'arm_integer_ne', 'vpred', pg, out, z)
    dirty = d.emit(tile, 'arm_any', 'bool', ne)
    tile.append(Instruction('workspace_store', args=(d.workspace_base(tile, flag), d.cast(tile, dirty, 'i32'))))


def _packed_row(d, a, b, width, k, panel_offset, columns, scales, groups=None):
    """One reduction chain per vector with no ZA reduction for a single row."""
    terms, iv = [], d.value('i64')
    group = 4 if k % 4 == 0 else 1
    pos = d.binary(terms, 'mul', iv, d.const(terms, group))
    lhs = d.binary(terms, 'add', d.workspace_base(terms, a, unit=4), pos)
    pg = columns[0][1]
    av = d.emit(terms, 'arm_workspace_load', 'vf32', pg, lhs,
                splat=group == 1, replicate_quad=group > 1)
    if groups:
        factor, span, bias = groups
        row = d.binary(terms, 'idiv', panel_offset, d.const(terms, span * width))
        block = d.binary(terms, 'add', row, d.binary(terms, 'idiv', pos, d.const(terms, span)))
        base_scale = d.binary(terms, 'add', d.workspace_base(terms, factor, unit=4),
                              d.binary(terms, 'mul', block, d.const(terms, width)))
        scales = [d.emit(terms, 'arm_workspace_load', 'vf32', pn,
                         d.binary(terms, 'add', base_scale, d.const(terms, t * d.lanes)), splat=False)
                  for t, (_, pn) in enumerate(columns)]
        if bias is not None:
            bias_index = d.binary(terms, 'add', base_scale, d.const(terms, (bias - factor) // 4))
            biases = [d.emit(terms, 'arm_workspace_load', 'vf32', pn,
                              d.binary(terms, 'add', bias_index, d.const(terms, t * d.lanes)), splat=False)
                      for t, (_, pn) in enumerate(columns)]
    start = d.binary(terms, 'add', d.workspace_base(terms, b, unit=1 if scales else 4), panel_offset)
    base = d.binary(terms, 'add', start, d.binary(terms, 'mul', pos, d.const(terms, width)))
    acc = tuple(d.value('vf32') for _ in columns)
    results = tuple(d.value('vf32') for _ in columns)
    updated = list(acc)
    wide = groups and bias is None and width == 4 * d.lanes
    if wide:
        pb = d.emit(terms, 'arm_predicate_bytes', 'vpred8', d.const(terms, width))
    for i in range(group):
        if wide:
            index = d.binary(terms, 'add', base, d.const(terms, i * width))
            raw_col = d.emit(terms, 'arm_load_i8', 'vi8', pb, index)
        for t, (_, pn) in enumerate(columns):
            if wide:
                x = d.emit(terms, 'arm_widen_quarter', 'vi32', raw_col, part=t)
                value = d.emit(terms, 'arm_cast', 'vf32', pn, x, source='i32', target='f32')
                bv = d.emit(terms, 'arm_mul', 'vf32', pn, value, scales[t])
            else:
                offset = d.binary(terms, 'add', base, d.const(terms, i * width + t * d.lanes))
                bv = (_expand_byte(d, terms, pn, offset, scales[t]) if scales else
                      d.emit(terms, 'arm_workspace_load', 'vf32', pn, offset, splat=False))
            if groups and bias is not None:
                bv = d.emit(terms, 'arm_sub', 'vf32', pn, bv, biases[t])
            updated[t] = d.emit(terms, 'arm_fma', 'vf32', pn, updated[t], av, bv,
                                streaming=True, **({'lane': i} if group > 1 else {}))
    return Instruction('reduce_group', args=tuple(updated), attrs=dict(
        iv=iv, extent=k // group, accs=acc, results=results, unroll_count=1), body=terms), results


def _centered_fields(d, source, setup, tables, full):
    """Evaluate a masked integer conversion and exact shift by a single table lookup."""
    defs = {op.result: op for op in source if op.result is not None}

    def literal(v, kind):
        splat = defs.get(v)
        if splat and splat.op == kind:
            c = defs.get(splat.args[0])
            if c and c.op == 'constant':
                return c.attrs['value']

    out = []
    for op in source:
        out.append(op)
        if op.op != 'arm_sub' or op.args[0] != full:
            continue
        cast = defs.get(op.args[1])
        if (not cast or cast.op != 'arm_cast' or cast.args[0] != full
                or cast.attrs.get('source') != 'i32' or cast.attrs.get('target') != 'f32'):
            continue
        field = defs.get(cast.args[-1])
        if not field or field.op != 'arm_integer_bit_and' or field.args[0] != full:
            continue
        mask = literal(field.args[-1], 'arm_splat_i32')
        bias = literal(op.args[2], 'arm_splat')
        # Every index must fit the streaming vector. Small integral offsets
        # make both the original subtraction and each table entry exact.
        if (mask is None or not 0 <= mask < d.lanes or bias is None
                or not 0 < bias < d.lanes or int(bias) != bias):
            continue
        if bias not in tables:
            ix = d.emit(setup, 'arm_index_i32', 'vi32', d.const(setup, -int(bias), 'i32'),
                        d.const(setup, 1, 'i32'))
            table = d.emit(setup, 'arm_cast', 'vf32', full, ix, source='i32', target='f32')
            tables[bias] = d.emit(setup, 'arm_reinterpret_i32', 'vi32', table)
        out.pop()
        bits = d.emit(out, 'arm_table_i32', 'vi32', tables[bias], field.result)
        out.append(Instruction('arm_reinterpret_f32', op.result, (bits,)))
    source[:] = out


def _stream_converted(d, rhs, col, count, k, a, m, pm, columns, guard):
    """Transpose a single-use expression in the remaining ZA storage."""
    from .vector_phases import walk
    from .sve_reduction import _fold_exact_products
    lanes = d.lanes
    width = _pack_width(rhs, lanes)
    fragments = width // lanes
    if k % width or fragments + len(columns) > 4:
        return None
    vector_row = m == 1 and fragments * len(columns) <= 4
    block = d.value('i64')
    body = []
    first = d.binary(body, 'mul', block, d.const(body, width))
    full = d.emit(body, 'arm_full_predicate', 'vpred')
    setup_at = len(body)
    setup, tables = [], {}
    reads, banks = {}, []
    for t, (local, pn) in enumerate(columns):
        row = d.value('i64')
        if vector_row and rhs.shape[0] % (lanes * len(columns)) == 0:
            limit = lanes
        else:
            remaining = d.binary(body, 'sub', count, local)
            limit = d.minimum(body, d.const(body, lanes), remaining)
            limit = d.emit(body, 'select', 'i64', d.binary(body, 'gt', limit, d.const(body, 0), 'bool'),
                           limit, d.const(body, 0))
        source, facts = [], {}
        absolute = d.binary(source, 'add', d.binary(source, 'add', col, local), row)
        d.streaming_reads = reads
        try:
            for i in range(fragments):
                pos = d.binary(source, 'add', first, d.const(source, i * lanes)) if i else first
                facts['full_chunk', pos, full] = (block, width, i * lanes)
                vector = d.vector_expression(rhs, (absolute, pos), 1, full, source, facts)
                bank = i * len(columns) + t if vector_row else len(columns) + i
                source.append(Instruction('arm_za_write', args=(full, row, vector),
                                          attrs={'tile': bank}))
        finally:
            d.streaming_reads = None
        if any((ins.op == 'arm_gather' and not ins.attrs.get('unit_stride')) or
               ins.op in ('if_values', 'if_value', 'for', 'while') for ins in walk(source)):
            return None
        split = _separate_banks(source, full) if fragments == 2 else None
        if vector_row:
            banks.append((source, split))
        else:
            if split is not None:
                source = split
            _fold_exact_products(source, (), streaming=True)
            _centered_fields(d, source, setup, tables, full)
        # When a single read supplies two table-decoded vectors, exposing
        # independent rows hides the load-to-lookup latency. Only complete
        # column bands can use a constant trip count.
        if (not vector_row and fragments == 2 and tables
                and rhs.shape[0] % (lanes * len(columns)) == 0):
            limit = lanes
        reads_loop = _loop(row, limit, source)
        # Bound independent vector addresses across the unrolled rows.
        # Two fragments decoded from a shared load need only one address.
        loads = sum(ins.op == 'arm_gather' for ins in walk(source))
        rows_per_group = 2 if loads > 1 else 4
        if (limit == lanes and loads == 1
                and sum(ins.op == 'load' for ins in walk(source)) <= 1):
            # Only a single contiguous read and at most one broadcast
            # factor per row leave room to overlap more independent rows.
            rows_per_group = min(2 * rows_per_group, lanes)
        reads_loop.attrs['unroll_count'] = rows_per_group
        body.append(reads_loop)
        if vector_row:
            continue
        stride = 2 if split is not None else 1
        for i in range(0, fragments, stride):
            inner, products = d.value('i64'), []
            step = d.binary(products, 'mul', inner, d.const(products, stride)) if split else inner
            base = d.binary(products, 'add', first, step)
            for part in range(stride):
                index = base
                if i or part:
                    index = d.binary(products, 'add', base, d.const(products, i * lanes + part))
                offset = d.binary(products, 'add', d.workspace_base(products, a, unit=4),
                                  d.binary(products, 'mul', index, d.const(products, m)))
                av = d.emit(products, 'arm_workspace_load', 'vf32', pm, offset, splat=False)
                bv = d.emit(products, 'arm_za_read_vertical_f32', 'vf32', pn, inner,
                            tile=len(columns) + i + part, inactive_lanes='unused')
                products.append(Instruction('arm_mopa', args=(pm, pn, av, bv), attrs={'tile': t}))
            consume = _loop(inner, lanes, products)
            consume.attrs['unroll_count'] = 4
            body.append(consume)
    if not reads:
        return None
    unit = None
    for node, axis in reads:
        contiguous = d.direct_view(node, axis, guard)
        unit = contiguous if unit is None else d.binary(guard, 'and', unit, contiguous, 'bool')
    if vector_row:
        paired = bool(banks) and all(new is not None for _, new in banks)
        for source, new in banks:
            if paired:
                source[:] = new
            _fold_exact_products(source, (), streaming=True)
            _centered_fields(d, source, setup, tables, full)
    body[setup_at:setup_at] = setup
    if vector_row:
        whole = rhs.shape[0] % (lanes * len(columns)) == 0
        return unit, _vector_row(d, body, block, first, width, k, a, columns, full, loads, paired, whole), False
    return unit, [_loop(block, k // width, body)], True


def lower(kernel, schedule, target, *, retain_rhs=False):
    from .sve_reduction import SVEReductionLowerer
    from .sme_operand_fusion import OperandExpression

    # Expand repeated input chunks at panel preparation time. Applying this
    # before partitioning may instead allocate the whole widened source.
    chunk_views = {n: repeated_chunk_view(*n.args, n.attr('axis'))
                   for n in kernel.nodes if n.op == 'take'}

    class PanelExpressions(SVEReductionLowerer):
        streaming_reads = None

        def load_view(self, node, indices, axis, predicate, body):
            value = OperandExpression.load_view(self, node, indices, axis, predicate, body)
            if self.streaming_reads is not None and axis >= 0 and node.shape[axis] != 1:
                assert body[-1].op == 'arm_gather' and body[-1].result == value
                self.streaming_reads[node, axis] = None
                body[-1].attrs['unit_stride'] = True
            return value

        def vector_expression(self, node, indices, axis, predicate, body, cache):
            # A repeated contiguous slice can be read directly without
            # materializing or unravelling the intermediate broadcast view.
            if node in chunk_views and axis == len(node.shape) - 1:
                chunk = cache.get(('full_chunk', indices[-1], predicate))
                repeat, span = chunk_views[node].args[0].shape[-2:]
                if chunk and chunk[1] == repeat * span and span % self.lanes == 0:
                    block, _, offset = chunk
                    phase = offset % span
                    key = ('slice', node, indices[:-1], block, phase, predicate)
                    if key not in cache:
                        base = self.binary(body, 'mul', block, self.const(body, span))
                        pos = self.binary(body, 'add', base, self.const(body, phase))
                        cache[key] = self.vector_expression(node.args[0], indices[:-1] + (pos,),
                                                            axis, predicate, body, cache)
                    return cache[key]
            return super().vector_expression(chunk_views.get(node, node), indices,
                                             axis, predicate, body, cache)
    dot, columns = _output_operands(kernel)
    left, right = dot.args[0], dot.args[1].args[0]
    m, n = dot.shape
    k = left.shape[1]
    height, width, _ = schedule.tile
    # A retained panel needs no transpose tiles. Use all four ZA outputs
    # to export independent vector chains if two full panels fit together.
    if retain_rhs and m == 1 and n % (2 * width) == 0:
        width *= 2
    # Start with the original ABI and no tensor temporaries. The panel and
    # accumulator below supply the values consumed by the final expression.
    bindings = Kernel(kernel.name, kernel.inputs)
    d = PanelExpressions(bindings, Schedule(matrix_engine='sve',
                            tile=(1, target.sve_bits // 32, 1)), target)
    d.kernel = kernel
    row_panels = _use_row_panels(m, n, width)
    a_stride = height if row_panels else m
    b_stride = n if row_panels else width
    # Only private replay storage has a validity word. Public workspace may
    # be uninitialized, shared with other kernels, or replaced by the caller.
    if retain_rhs:
        valid = d.reserve_workspace(4, pinned=True)
        assert valid == 0 and 1 <= m <= height and not row_panels and n % width == 0
    a = d.reserve_workspace(4 * a_stride * k, pinned=True)
    blocks = _group_bytes(right) if retain_rhs and m == 1 else None
    compact = blocks or (_byte_factors(right) if retain_rhs else None)
    unit_bytes = 1 if compact else 4
    b = d.reserve_workspace(unit_bytes * (n if retain_rhs else b_stride) * k, pinned=True)
    tracked = _inline_codes(blocks, target, m)
    if tracked:
        raw = blocks[0].args[0]
        snapshot = d.reserve_workspace(n * k, pinned=True)
    scales = []
    main, panel, stream, tile, reduction, stores = [], [], [], [], [], []
    zero = d.const(main, 0)
    if row_panels:
        main.append(_pack(d, right, zero, n, k, n, b))
    else:
        if (left.op == 'input' and 1 < m <= d.lanes and not m & (m - 1)
                and d.lanes % m == 0 and k % d.lanes == 0):
            main.append(_zip_rows(d, left, k, m, a))
        else:
            main.append(_pack(d, left, zero, m, k, m, a))
    panel_id, row_id, kk, rr = (d.value('i64') for _ in range(4))
    raw_rhs = right.op == 'input'
    # One accumulator band consumes the panel exactly once. With two spare ZA
    # tiles a local transpose costs less traffic than strided scatter stores.
    staged_rhs = not retain_rhs and not raw_rhs and not row_panels and m <= height and width <= 2 * height
    if row_panels:
        start, rows = _tile_span(d, panel, row_id, height, m)
        panel.append(_pack(d, left, start, rows, k, height, a))
        col, count = _tile_span(d, tile, panel_id, width, n)
        sides, side_start, side_count = main, zero, n
    else:
        col, count = _tile_span(d, panel, panel_id, width, n)
        panel_offset = d.binary(panel, 'mul', col, d.const(panel, k)) if retain_rhs else None
        pack_rhs = _pack(d, compact[0] if compact else right, col, count, k, width, b,
                         row_major=staged_rhs, panel_offset=panel_offset, storage='i8' if compact else 'f32')
        if retain_rhs:
            ready = d.emit(main, 'workspace_load', 'i32', d.workspace_base(main, valid))
            refresh = d.binary(main, 'eq', ready, d.const(main, 0, 'i32'), 'bool')
            if blocks:
                parts = k // blocks[2]
                factor = d.reserve_workspace(4 * n * parts, pinned=True)
                start_factor = d.binary(panel, 'mul', col, d.const(panel, parts))
                factors = _pack(d, blocks[1], col, count, parts, width, factor, panel_offset=start_factor)
                bias = None
                pack_fields = [factors]
                if blocks[3] is not None:
                    bias = d.reserve_workspace(4 * n * parts, pinned=True)
                    pack_fields.append(_pack(d, blocks[3], col, count, parts, width, bias, panel_offset=start_factor))
                panel.append(Instruction('if', args=(refresh,), body=pack_fields))
            elif compact:
                factor = d.reserve_workspace(n * 4, pinned=True)
                row, fill = d.value('i64'), []
                x = d.expression(compact[1], (row, zero), fill, {})
                dest = d.binary(fill, 'add', d.workspace_base(fill, factor),
                                d.binary(fill, 'mul', row, d.const(fill, 4)))
                fill.append(Instruction('workspace_store', args=(dest, x)))
                main.append(Instruction('if', args=(refresh,), body=[_loop(row, n, fill)]))
            if tracked:
                flag = _refresh_panel(d, panel, raw, snapshot, width, k, panel_offset, col, refresh, valid, pack_rhs)
            else:
                panel.append(Instruction('if', args=(refresh,), body=[pack_rhs]))
        elif raw_rhs:
            unit = d.direct_view(right, 1, panel)
            strided = d.emit(panel, 'logical_not', 'bool', unit)
            panel.append(Instruction('if', args=(strided,), body=[pack_rhs]))
        else:
            panel.append(pack_rhs)
        sides, side_start, side_count = panel, col, count
    # Capture side inputs before entering streaming mode, where SME may not
    # support gathers. Each output row reuses the same contiguous values.
    column_buffers = {}
    for side in columns:
        base = d.reserve_workspace(4 * b_stride, pinned=True)
        column_buffers[side] = base
        lane, body = d.value('i64'), []
        indices = d.broadcast_indices(body, (zero, d.binary(body, 'add', side_start, lane)), side.shape)
        scalar = d.expression(side, indices, body, {})
        dest = d.binary(body, 'add', d.workspace_base(body, base),
                        d.binary(body, 'mul', lane, d.const(body, 4)))
        body.append(Instruction('workspace_store', args=(dest, scalar)))
        sides.append(_loop(lane, side_count, body))
    # The remaining vector instructions execute in streaming mode.
    d.lanes = height
    if not row_panels:
        start, rows = _tile_span(d, tile, row_id, height, m)
    pm = d.emit(tile, 'arm_predicate', 'vpred', rows)
    clear = Instruction('arm_za_zero')
    tile.append(clear)

    def offset(body, base, extent, at, unit=4):
        return d.binary(body, 'add', d.workspace_base(body, base, unit=unit),
                        d.binary(body, 'add', d.binary(body, 'mul', kk, d.const(body, extent)), at))

    av = d.emit(reduction, 'arm_workspace_load', 'vf32', pm,
                offset(reduction, a, a_stride, d.const(reduction, 0) if row_panels else start), splat=False)
    global_row = d.binary(stores, 'add', start, rr)
    export, column_masks = [], []
    for t in range(width // height):
        local_col = d.const(tile, t * height)
        pn = (d.emit(tile, 'arm_full_predicate', 'vpred') if (staged_rhs or retain_rhs) and m == 1 and n % width == 0 else
              d.emit(tile, 'arm_predicate', 'vpred', d.binary(tile, 'sub', count, local_col)))
        column_masks.append((local_col, pn))
        packed_col = d.binary(tile, 'add', col, local_col) if row_panels else local_col
        read_col = d.binary(tile, 'add', panel_offset, packed_col) if retain_rhs else packed_col
        index = offset(reduction, b, b_stride, read_col, unit_bytes)
        if compact and not blocks:
            at = d.binary(tile, 'add', col, local_col)
            at = d.binary(tile, 'add', d.workspace_base(tile, factor, unit=4), at)
            scale = d.emit(tile, 'arm_workspace_load', 'vf32', pn, at, splat=False)
            scales.append(scale)
            bv = _expand_byte(d, reduction, pn, index, scale)
        else:
            bv = d.emit(reduction, 'arm_workspace_load', 'vf32', pn, index, splat=False)
        reduction.append(Instruction('arm_mopa', args=(pm, pn, av, bv), attrs={'tile': t}))
        live = d.binary(tile, 'lt', local_col, count, 'bool')
        write = []
        value = d.emit(write, 'arm_za_read', 'vf32', pn, rr, tile=t)
        indices = (global_row, d.binary(write, 'add', col, local_col))
        if kernel.outputs[0] is not dot:
            cache = {d.group_key(dot, indices, 1): value}
            for side, base in column_buffers.items():
                offset_col = d.binary(export, 'add', d.workspace_base(export, base, unit=4), packed_col)
                vector = d.emit(export, 'arm_workspace_load', 'vf32', pn, offset_col, splat=False)
                side_indices = d.broadcast_indices(write, indices, side.shape)
                cache[d.group_key(side, side_indices, len(side.shape) - 1)] = vector
            value = d.vector_expression(kernel.outputs[0], indices, 1, pn, write, cache)
        dest = d.linear_offset((m, n), indices, write)
        write.append(Instruction('arm_store', args=(pn, dest, value), attrs={'output': 0}))
        stores.append(Instruction('if', args=(live,), body=write))
    packed_loop = _loop(kk, k, reduction)
    stream_args = (start, rows) if row_panels else (col, count)
    if retain_rhs:
        stream_args += (panel_offset,)
        packed_loop.attrs['unroll_count'] = 4
    if retain_rhs and m == 1:
        tile.remove(clear)
        products, result = _packed_row(d, a, b, width, k, panel_offset, column_masks, scales,
                                      (factor, blocks[2], bias) if blocks else None)
        if tracked:
            pg = column_masks[0][1]
            _lookahead(d, tile, products, result, pg, panel_offset, b, snapshot, raw, width, n, k, flag)
        else:
            tile.append(products)
        first_row = d.const(tile, 0)
        for t, (_, pn) in enumerate(column_masks):
            tile.append(Instruction('arm_za_write', args=(pn, first_row, result[t]), attrs={'tile': t}))
    elif raw_rhs:
        unit = d.direct_view(right, 1, tile)
        direct_loop = _transpose_and_accumulate(d, right, col, count, k, a, m, pm, column_masks)
        tile.append(Instruction('if', args=(unit,), body=[direct_loop]))
        strided = d.emit(tile, 'logical_not', 'bool', unit)
        tile.append(Instruction('if', args=(strided,), body=[packed_loop]))
    elif staged_rhs:
        converted = _stream_converted(d, right, col, count, k, a, m, pm, column_masks, panel)
        fallback = _transpose_and_accumulate(d, right, col, count, k, a, m, pm, column_masks, staged=b)
        if converted is None:
            tile.append(fallback)
        else:
            unit, direct, accumulates_in_za = converted
            strided = d.emit(panel, 'logical_not', 'bool', unit)
            flag = d.emit(panel, 'select', 'i64', unit, d.const(panel, 1), d.const(panel, 0))
            stream_args += (flag,)
            panel.remove(pack_rhs)
            panel.append(Instruction('if', args=(strided,), body=[pack_rhs]))
            use_direct = d.binary(tile, 'eq', flag, d.const(tile, 1), 'bool')
            use_staged = d.emit(tile, 'logical_not', 'bool', use_direct)
            # A Z-register reduction overwrites the live ZA slice at export.
            # Only the staged FMOPA fallback reads an initial ZA accumulator.
            staged = [fallback]
            if not accumulates_in_za:
                tile.remove(clear)
                staged.insert(0, clear)
            tile.append(Instruction('if', args=(use_direct,), body=direct))
            tile.append(Instruction('if', args=(use_staged,), body=staged))
    else:
        tile.append(packed_loop)
    tile.extend(export)
    tile.append(_loop(rr, rows, stores))
    row_grid = row_id, (m + height - 1) // height
    column_grid = panel_id, (n + width - 1) // width
    outer, inner = (row_grid, column_grid) if row_panels else (column_grid, row_grid)
    stream.append(_loop(*inner, tile))
    panel.append(Instruction('arm_stream', args=stream_args, body=stream))
    main.append(_loop(*outer, panel))
    program = d.make_program(d.prologue + main)
    return replace(program, schedule=schedule, sve_bits=target.sve_bits)
