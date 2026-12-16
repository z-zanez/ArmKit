"""ZA row/column movement for bit-preserving FP32 view materialization."""
from dataclasses import replace
import math

from .lowering import Instruction
from .packing_tiles import static_tiles
from .schedule import Schedule


def is_transpose(kernel):
    return (len(kernel.outputs) == 1 and kernel.outputs[0].op == 'transpose'
            and len(kernel.outputs[0].shape) == 2 and kernel.outputs[0].dtype.value == 'f32'
            and all(node.op in {'input', 'transpose'} for node in kernel.nodes))


def transpose_seed(kernel, target):
    if (not is_transpose(kernel) or not target.sme_bits or not target.sve_bits
            or not {'sme', 'sve', 'sve2'} <= set(target.features)):
        return None
    lanes = target.sme_bits // 32
    shape = kernel.outputs[0].shape
    # Several full tiles amortize entry to the local streaming region.
    if min(shape) < lanes or math.prod(shape) < 4 * lanes * lanes:
        return None
    return Schedule(matrix_engine='sme', tile=(lanes, lanes, 1))


def lower_transpose(kernel, schedule, target):
    from .arm import SVEElementwiseLowerer
    from .sve_materialize import lower_transpose as lower_vector_transpose
    target.require('sme', 'sve', 'sve2')
    if not target.sme_bits or not target.sve_bits:
        raise ValueError('ZA materialization requires verified SME and SVE lengths')
    lanes = target.sme_bits // 32
    expected = Schedule(matrix_engine='sme', tile=(lanes, lanes, 1))
    if schedule != expected or not is_transpose(kernel):
        raise NotImplementedError('ZA materialization requires the plain contiguous transpose schedule')
    vector_schedule = Schedule(matrix_engine='sve', tile=(1, target.sve_bits // 32, 1))
    lowerer = SVEElementwiseLowerer(kernel, vector_schedule, target)
    fallback = lower_vector_transpose(lowerer)
    lowerer.schedule = schedule
    node = lowerer.output
    m, n = node.shape
    if not m or not n:
        return replace(lowerer.make_program([], workspace_bytes=0), sve_bits=target.sve_bits)
    leaf, _ = lowerer.view(node)
    guard = []
    stride = lowerer.view_stride(node, 0, guard)
    forward = lowerer.binary(guard, 'eq', stride, lowerer.const(guard, 1), 'bool')
    other = lowerer.emit(guard, 'logical_not', 'bool', forward)
    # Peel real edges; aligned loops retain their established lowering.
    if m % lanes or n % lanes:
        region = _edge_tiles(lowerer, node, leaf, lanes)
        body = guard + [Instruction('if', args=(forward,), body=[Instruction('arm_stream', body=region)]),
                        Instruction('if', args=(other,), body=fallback.body)]
        return replace(lowerer.make_program(body, workspace_bytes=0), sve_bits=target.sve_bits)
    region, columns, tile = [], [], []
    ri, ci, load_row, store_row = (lowerer.value('i64') for _ in range(4))
    row = lowerer.binary(columns, 'mul', ri, lowerer.const(columns, lanes))
    col = lowerer.binary(tile, 'mul', ci, lowerer.const(tile, lanes))
    height = lowerer.minimum(tile, lowerer.const(tile, lanes),
        lowerer.binary(tile, 'sub', lowerer.const(tile, m), row))
    width = lowerer.minimum(tile, lowerer.const(tile, lanes),
        lowerer.binary(tile, 'sub', lowerer.const(tile, n), col))
    pm = lowerer.emit(tile, 'arm_predicate', 'vpred', height)
    pn = lowerer.emit(tile, 'arm_predicate', 'vpred', width)
    loads = []
    current = lowerer.binary(loads, 'add', col, load_row)
    offset = lowerer.view_offset(node, (row, current), loads)
    address = lowerer.binary(loads, 'mul', offset, lowerer.const(loads, 4))
    bits = lowerer.emit(loads, 'arm_source_words', 'vi32', pm, address, input=lowerer.inputs[leaf])
    loads.append(Instruction('arm_za_write_i32', args=(pm, load_row, bits), attrs={'tile': 0}))
    tile.append(Instruction('for', attrs={'iv': load_row, 'extent': width}, body=loads))
    stores = []
    bits = lowerer.emit(stores, 'arm_za_read_vertical_i32', 'vi32', pn, store_row, tile=0)
    current = lowerer.binary(stores, 'add', row, store_row)
    offset = lowerer.binary(stores, 'add', lowerer.binary(stores, 'mul', current,
                            lowerer.const(stores, n)), col)
    stores.append(Instruction('arm_store_i32', args=(pn, offset, bits), attrs={'output': 0}))
    tile.append(Instruction('for', attrs={'iv': store_row, 'extent': height}, body=stores))
    columns.append(Instruction('for', attrs={'iv': ci, 'extent': (n + lanes - 1) // lanes}, body=tile))
    region.append(Instruction('for', attrs={'iv': ri, 'extent': (m + lanes - 1) // lanes}, body=columns))
    body = guard + [Instruction('if', args=(forward,), body=[Instruction('arm_stream', body=region)]),
                    Instruction('if', args=(other,), body=fallback.body)]
    return replace(lowerer.make_program(body, workspace_bytes=0), sve_bits=target.sve_bits)


def _edge_tiles(lowerer, node, leaf, lanes):
    def tile(body, starts, extents):
        row, col = starts
        height, width = extents
        pm = (lowerer.emit(body, 'arm_full_predicate', 'vpred') if height == lanes else
              lowerer.emit(body, 'arm_predicate', 'vpred', lowerer.const(body, height)))
        pn = (lowerer.emit(body, 'arm_full_predicate', 'vpred') if width == lanes else
              lowerer.emit(body, 'arm_predicate', 'vpred', lowerer.const(body, width)))
        load_row, store_row = lowerer.value('i64'), lowerer.value('i64')
        loads = []
        current = lowerer.binary(loads, 'add', col, load_row)
        offset = lowerer.view_offset(node, (row, current), loads)
        address = lowerer.binary(loads, 'mul', offset, lowerer.const(loads, 4))
        bits = lowerer.emit(loads, 'arm_source_words', 'vi32', pm, address, input=lowerer.inputs[leaf])
        loads.append(Instruction('arm_za_write_i32', args=(pm, load_row, bits), attrs={'tile': 0}))
        body.append(Instruction('for', attrs={'iv': load_row, 'extent': width}, body=loads))
        stores = []
        bits = lowerer.emit(stores, 'arm_za_read_vertical_i32', 'vi32', pn, store_row, tile=0)
        current = lowerer.binary(stores, 'add', row, store_row)
        offset = lowerer.binary(stores, 'add', lowerer.binary(stores, 'mul', current,
                                lowerer.const(stores, node.shape[1])), col)
        stores.append(Instruction('arm_store_i32', args=(pn, offset, bits), attrs={'output': 0}))
        body.append(Instruction('for', attrs={'iv': store_row, 'extent': height}, body=stores))
    region = []
    static_tiles(lowerer, node.shape, lanes, region, tile)
    return region
