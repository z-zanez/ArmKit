"""Bound ZA read batches before lane-wise epilogues and final C stores."""

from .lowering import Instruction


def grouped_export(l, body, a_tiles, b_tiles, words):
    width = l.schedule.za_export_rows
    nc = len(b_tiles)
    for r, (start, active, _, _) in enumerate(a_tiles):
        full = l.binary(body, 'idiv', active, l.const(body, width))
        complete = l.binary(body, 'mul', full, l.const(body, width))
        remaining = l.binary(body, 'sub', active, complete)

        def batch(iv, count, origin):
            block, pending = [], []
            base = l.binary(block, 'add', origin,
                            l.binary(block, 'mul', iv, l.const(block, count)))
            # Read all slices before consuming any. Defined merges are retained;
            # at most count * nc vectors are live, independent of full tile height.
            for offset in range(count):
                ri = l.binary(block, 'add', base, l.const(block, offset))
                for c, (col, _, _, _) in enumerate(b_tiles):
                    value = l.za_row(block, words[c], ri, r * nc + c, integer=not l.half)
                    pending.append((ri, col, words[c], value))
            for ri, col, predicate, value in pending:
                valid = l.binary(block, 'lt', col, l.column_extent(block), 'bool')
                store = []
                row = l.global_row(store, l.binary(store, 'add', start, ri))
                column = l.global_column(store, col)
                if l.converted is not None:
                    floating = value if l.half else l.emit(store, 'arm_i32_to_f32', 'vf32', predicate, value)
                    value = l.epilogue(l.output, row, column, predicate, floating, store,
                                       {l.converted: floating})
                position = l.binary(store, 'add',
                    l.binary(store, 'mul', row, l.const(store, l.n)), column)
                store.append(Instruction('arm_store' if l.converted is not None else 'arm_store_i32',
                                         args=(predicate, position, value), attrs={'output': 0}))
                block.append(Instruction('if', args=(valid,), body=store))
            return block

        iv = l.value('i64')
        zero = l.const(body, 0)
        body.append(l.za_output_loop(iv, full, batch(iv, width, zero)))
        tail = l.value('i64')
        body.append(l.za_output_loop(tail, remaining, batch(tail, 1, complete)))
