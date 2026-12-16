"""Load two source rows and zip their halfword bits directly for SME MOPA."""


def load_rhs(l, body, group, tiles):
    operand = l.dot.args[1]
    leaf, _ = l.view(operand)
    stride = l.view_stride(operand, 1, body)
    dtype = 'vbf16' if l.input_dtype == 'bf16' else 'vf16'
    first_k = l.binary(body, 'mul', group, l.const(body, 2))
    vectors = []
    for first in range(0, len(tiles), 2):
        local_col = tiles[first][0]
        count = tiles[first][1]
        if first + 1 < len(tiles):
            count = l.binary(body, 'add', count, tiles[first + 1][1])
        has_columns = l.binary(body, 'gt', count, l.const(body, 0), 'bool')
        column = l.emit(body, 'select', 'i64', has_columns,
                        l.global_column(body, local_col), l.const(body, 0))
        rows = []
        for offset in range(2):
            k = l.binary(body, 'add', first_k, l.const(body, offset))
            valid = l.binary(body, 'lt', k, l.const(body, l.k), 'bool')
            safe_k = l.emit(body, 'select', 'i64', valid, k, l.const(body, 0))
            active = l.emit(body, 'select', 'i64', valid, count, l.const(body, 0))
            pg = l.emit(body, 'arm_predicate_halfs', 'vpred16', active)
            position = l.view_offset(operand, (safe_k, column), body)
            rows.append(l.emit(body, 'arm_source_halfs', dtype, pg, position, stride,
                               input=l.inputs[leaf]))
        for half in range(min(2, len(tiles) - first)):
            vectors.append(l.emit(body, 'arm_zip_halfs', dtype, *rows, half=half))
    return vectors
