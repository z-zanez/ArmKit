"""Consume completed SME rows through the existing SVE expression evaluator."""
from .lowering import Instruction
from .schedule import Schedule
from .sve_reduction import SVEReductionLowerer, _OUTPUT_STORES
from .sve_reduction_group import horizontal_values
from .sve_row_cache import RowCache, cached_row_nodes
from .sve_row_schedule import row_reduction_groups


def can_buffer_rows(lowerer):
    schedule = lowerer.schedule
    # A slot may be reused only after every column of its row has arrived.
    return schedule.tile_order == 'row-major' and not schedule.panel_columns


def row_band_span(lowerer):
    schedule = lowerer.schedule
    rows, columns, _ = schedule.tile
    group = schedule.tile_group
    # Multiple column groups interleave unfinished rows within one row group.
    if group and group[1] * columns < lowerer.dot.shape[1]:
        rows *= group[0]
    return rows


def row_offset(lowerer, row, column, body):
    local = lowerer.binary(body, 'rem', row, lowerer.const(body, lowerer.buffered_row_span))
    position = lowerer.binary(body, 'add',
        lowerer.binary(body, 'mul', local, lowerer.const(body, lowerer.dot.shape[1])), column)
    return lowerer.binary(body, 'add',
        lowerer.workspace_base(body, lowerer.buffered_row_base, unit=4), position)


class BufferedRowConsumer:
    """Share parent IR identity/allocation while keeping row-local facts private."""

    group_key = staticmethod(SVEReductionLowerer.group_key)
    linear_offset = SVEReductionLowerer.linear_offset

    def __init__(self, lowerer, *, producer=None, prepare_cache=True):
        self.lowerer = lowerer
        self.schedule = Schedule(matrix_engine='sve', tile=(1, 2 * lowerer.lanes, 1),
                                 math_mode=lowerer.schedule.math_mode)
        producer = lowerer.buffered_frontier if producer is None else producer
        from .sme_row_frontier import consumer_graph
        self.kernel, self.product, self.replacements = consumer_graph(lowerer.kernel, producer)
        self.region_values, self.row_cache_values, self.materialized = {}, {}, {}
        self.region_vectorize = True
        self.cache = RowCache(self, lowerer.dot.shape,
                              cached_row_nodes(self, demand=False, peak=False, cost=False) if prepare_cache else ())

    def __getattr__(self, name):
        return getattr(self.lowerer, name)

    def vector_expression(self, node, indices, axis, predicate, body, cache):
        if node is self.product:
            key = self.group_key(node, indices, axis)
            if key not in cache:
                offset = row_offset(self.lowerer, indices[0], indices[1], body)
                integer = node.dtype.value == 'i32'
                cache[key] = self.emit(body, 'arm_workspace_load_i32' if integer else 'arm_workspace_load',
                    'vi32' if integer else 'vf32', predicate, offset, splat=axis < 0)
            return cache[key]
        return SVEReductionLowerer.vector_expression(self, node, indices, axis, predicate, body, cache)

    def consume(self, body, row):
        self.cache.install()
        try:
            for group in row_reduction_groups(self):
                with self.cache.consumer(tuple(node.args[0] for node in group)):
                    values = horizontal_values(self, group, (row,), body)
                self.region_values.update(zip(group, values))
            from .sme_row_outputs import output_scans
            body.extend(output_scans(self, row))
        finally:
            self.cache.restore()

    def output_scan(self, row, outputs):
        """Emit one coordinate domain; only this scan shares vector SSA values."""
        width = self.product.shape[1]
        full = outputs[0][1].shape == self.product.shape
        columns, cache = [], {}
        chunk = self.value('i64')
        column = self.binary(columns, 'mul', chunk, self.const(columns, self.lanes)) if full else self.const(columns, 0)
        count = self.binary(columns, 'sub', self.const(columns, width), column) if full else self.const(columns, 1)
        predicate = self.emit(columns, 'arm_predicate', 'vpred', count)
        with self.cache.consumer(tuple(output for _, output in outputs)):
            for slot, output in outputs:
                coordinates = (row, column) if full else (row,) + ((column,) if len(output.shape) == 2 else ())
                value = self.vector_expression(output, coordinates, 1 if full else -1, predicate, columns, cache)
                offset = (self.binary(columns, 'add', self.binary(columns, 'mul', row,
                    self.const(columns, width)), column) if full else row)
                columns.append(Instruction(_OUTPUT_STORES[output.dtype.value], args=(predicate, offset, value),
                                           attrs={'output': slot}))
        if full:
            return [Instruction('for', attrs={'iv': chunk, 'extent': (width+self.lanes-1)//self.lanes}, body=columns)]
        return columns


def output_buffered_row(lowerer, body, row, ri, tile_info):
    frontier = lowerer.buffered_frontier
    producer = (BufferedRowConsumer(lowerer, producer=lowerer.dot, prepare_cache=False)
                if frontier is not lowerer.dot else None)
    n = lowerer.dot.shape[1]
    integer = frontier.dtype.value == 'i32'
    for tile, column, _, predicate in tile_info:
        active = lowerer.binary(body, 'lt', column, lowerer.const(body, n), 'bool')
        nested = []
        value = lowerer.za_row(nested, predicate, ri, tile)
        if producer is not None:
            cache = {producer.group_key(producer.product, (row, column), 1): value}
            value = producer.vector_expression(producer.replacements[frontier],
                (row, column), 1, predicate, nested, cache)
        offset = row_offset(lowerer, row, column, nested)
        nested.append(Instruction('arm_workspace_store_i32' if integer else 'arm_workspace_store',
                                  args=(predicate, offset, value)))
        body.append(Instruction('if', args=(active,), body=nested))
    end = lowerer.binary(body, 'add', tile_info[0][1], lowerer.const(body, lowerer.schedule.tile[1]))
    last = lowerer.binary(body, 'ge', end, lowerer.const(body, n), 'bool')
    consume = []
    BufferedRowConsumer(lowerer).consume(consume, row)
    body.append(Instruction('if', args=(last,), body=consume))
