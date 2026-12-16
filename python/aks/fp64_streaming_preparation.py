"""FP64 ZA transpose preparation inside one compute streaming region."""
from dataclasses import replace
from .lowering import Instruction
from . import sve_fp64_codegen

LOAD = 'arm_f64_za_pack_load'
STORE = 'arm_f64_za_pack_store'


def select_schedule(kernel, schedule, *, compiler, target, backend):
    from .sme_fp64_direct import eligible
    if (schedule.threads != 1 or schedule.shared_packing or schedule.matrix_engine != 'sme'
            or not target.sme_bits or target.sme_bits != target.sve_bits
            or 'sme-fa64' not in target.features or len(kernel.outputs) != 1
            or kernel.outputs[0].op != 'matmul'
            or any(n.dtype.value != 'f64' or n.op not in {'input', 'index', 'transpose', 'matmul'}
                   for n in kernel.nodes) or eligible(kernel, schedule, target)
            or schedule.packed_layout != 'panel-major'):
        return schedule
    dot = kernel.outputs[0]
    if min(*dot.shape, dot.args[0].shape[1]) < 2 * (target.sme_bits // 64):
        return schedule
    candidate = replace(schedule, za_pack=True, streaming_packing=True)
    estimate = compiler.inspect(kernel, schedule=candidate, target=target, backend=backend)
    return candidate if estimate.workspace_bytes <= 1 << 30 else schedule


def pack(lowerer, operand, axis, base, fallback):
    block = transpose_pack(lowerer, operand, axis, base, fallback)
    def mark(instructions):
        for ins in instructions:
            if ins.op == 'arm_f64_load':
                ins.attrs['fa64_direct'] = True
            mark(ins.body)
    mark(block)
    return block


def emit_c(e, ins, depth):
    pg, index, offset = (v.name for v in ins.args)
    tile = ins.attrs['tile']
    if ins.op == LOAD:
        address = f'((const double *)arg_input_{ins.attrs["input"]} + {offset})'
        call = f'svld1_hor_za64({tile}, (uint32_t){index}, {pg}, {address});'
    else:
        call = f'svst1_ver_za64({tile}, (uint32_t){index}, {pg}, ((double *)workspace + {offset}));'
    e.lines.append('  ' * depth + call)


def emit_llvm(e, ins):
    pg, index, offset = (e.values[v.name] for v in ins.args)
    base = e.pointer('inputs', ins.attrs['input']) if ins.op == LOAD else '%workspace'
    address = e.temp(f'getelementptr double, ptr {base}, i64 {offset}')
    row = e.temp(f'trunc i64 {index} to i32')
    operation = 'ld1d.horiz' if ins.op == LOAD else 'st1d.vert'
    e.emit_line(e.intrinsic('llvm.aarch64.sme.' + operation, 'void',
        [sve_fp64_codegen.VP, 'ptr', 'i32 immarg', 'i32'],
        [pg, address, str(ins.attrs['tile']), row]))


def transpose_pack(self, operand, axis, base, fallback):
    lanes, extent = self.lanes, operand.shape[axis]
    if (self.schedule.packed_layout != 'panel-major' or min(extent, self.k) < lanes
            or extent * self.k < 4 * lanes * lanes):
        return fallback
    guard = []
    stride = self.view_stride(operand, 1-axis, guard)
    contiguous = self.binary(guard, 'eq', stride, self.const(guard, 1), 'bool')
    other = self.emit(guard, 'logical_not', 'bool', contiguous)
    region, panels = [], []
    panel = self.value('i64')
    start = self.binary(panels, 'mul', panel, self.const(panels, lanes))
    height = self.minimum(panels, self.const(panels, lanes),
                          self.binary(panels, 'sub', self.const(panels, extent), start))
    pm = self.emit(panels, 'arm_f64_predicate', 'vpred64', height)
    leaf, _ = self.view(operand)

    # ZA has eight .d tiles. Row-wise loading visits a contiguous K strip
    # before returning to the next row; column-wise export keeps the old ABI.
    def strip(body, kk, count):
        rows, stores = [], []
        row = self.value('i64')
        coordinate = self.binary(rows, 'add', start, row)
        columns = []
        for tile in range((count+lanes-1)//lanes):
            width = min(lanes, count-tile*lanes)
            begin = self.binary(body, 'add', kk, self.const(body, tile*lanes))
            pg = self.emit(body, 'arm_f64_predicate', 'vpred64', self.const(body, width))
            indices = (coordinate, begin) if axis == 0 else (begin, coordinate)
            address = self.view_offset(operand, indices, rows)
            rows.append(Instruction(LOAD, args=(pg, row, address),
                                    attrs={'input': self.inputs[leaf], 'tile': tile}))
            columns.append((tile, begin, width))
        # Tile operations already supply independent memory instructions. Keep
        # row/column loops rolled to avoid a second multiplicative expansion.
        loop_hints = {'unroll': False} if len(columns) > 1 else {}
        body.append(Instruction('for', attrs={'iv': row, 'extent': height, **loop_hints}, body=rows))
        for tile, begin, width in columns:
            col, output = self.value('i64'), []
            k_index = self.binary(output, 'add', begin, col)
            address = self.packed_offset(output, panel, k_index, base)
            output.append(Instruction(STORE, args=(pm, col, address), attrs={'tile': tile}))
            stores.append(Instruction('for', attrs={'iv': col, 'extent': width, **loop_hints}, body=output))
        body.extend(stores)

    span = 8*lanes
    full, tail = divmod(self.k, span)
    if full:
        tiles, block = [], self.value('i64')
        kk = self.binary(tiles, 'mul', block, self.const(tiles, span))
        strip(tiles, kk, span)
        panels.append(Instruction('for', attrs={'iv': block, 'extent': full}, body=tiles))
    if tail:
        strip(panels, self.const(panels, full*span), tail)
    region.append(Instruction('for', attrs={'iv': panel, 'extent': (extent+lanes-1)//lanes}, body=panels))
    return guard + [Instruction('if', args=(contiguous,), body=[Instruction('arm_stream', body=region)]),
                    Instruction('if', args=(other,), body=fallback)]
