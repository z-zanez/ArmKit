"""Tile adjacent output rows, retaining the original FP64 expression tree."""
from functools import lru_cache

from .access_analysis import AccessAnalysis
from .cache_locality import private_l2_bytes
from .lowering import Instruction


def _adjacent_use_count(coordinates, step):
    """Count source positions used by both adjacent output cells."""
    dy, dx = step
    return sum((y + dy, x + dx) in coordinates for y, x in coordinates)


def lower_neighborhood(lowerer, outputs):
    rows_per_tile, groups = 2, 2
    if len(outputs) != 1:
        return None
    output_id, out = outputs[0]
    if len(out.shape) != 2:
        return None
    m, n = out.shape
    lanes = lowerer.lanes
    if not m or n < lanes:
        return None
    analysis = AccessAnalysis()
    origins = {}
    source = None
    for node in lowerer.kernel.nodes:
        if not node.shape or node.op not in ('index', 'transpose'):
            continue
        view = analysis.view(node)
        if (not view or node.shape != out.shape or len(view.leaf.shape) != 2
                or any(a.input_axis != i or a.multiplier != 1 for i, a in enumerate(view.axes))):
            return None
        if source is not None and view.leaf != source:
            return None
        source = view.leaf
        origins[node] = view.origin
    if source is None or len(origins) < 2:
        return None
    y_offsets, x_offsets = zip(*origins.values())
    # Every nonscalar leaf used by the expression must be a translated field.
    @lru_cache(None)
    def supported(node):
        if node in origins or not node.shape:
            return True
        return node.op in ('add','sub','mul','div','fma','sqrt','abs') and all(supported(a) for a in node.args)
    if not supported(out):
        return None
    # A dense footprint can reuse one coefficient across a larger output tile.
    # Keep irregular neighborhoods on the established traversal.
    coordinates = set(origins.values())
    height = max(y_offsets) - min(y_offsets) + 1
    width = max(x_offsets) - min(x_offsets) + 1
    local_coefficients = (
        height * width == len(coordinates)
        and min(height, width) >= 3
        and len(coordinates) > 16
    )
    if local_coefficients:
        rows_per_tile, groups = 4, 2
        cache = private_l2_bytes(lowerer.target)
        input_rows = height + rows_per_tile - 1
        live_bytes = 8 * (input_rows * source.shape[1] + rows_per_tile * n)
        # A complete strip that fits in private L2 can spend more lanes on
        # columns, shortening the row-wise accumulator live ranges.
        strip_bytes = 8 * (source.shape[0] * source.shape[1] + m * n)
        if cache and (strip_bytes <= cache or live_bytes > cache // 2) and len(coordinates) <= 32:
            rows_per_tile, groups = 2, 4
    else:
        cache = private_l2_bytes(lowerer.target)
        resident = cache and 8 * (source.shape[0] * source.shape[1] + m * n) <= cache // 2
        if len(coordinates) < 9:
            # Equal vector starts in neighboring rows can share a load.
            # Horizontally shifted windows share cache lines rather than
            # vector registers unless the shift is a whole vector.
            vertical = _adjacent_use_count(coordinates, (1, 0))
            horizontal = _adjacent_use_count(coordinates, (0, 1))
            if cache is None or not (vertical or horizontal):
                return None
            if vertical > horizontal and m >= 2:
                rows_per_tile, groups = 2, 2
            else:
                rows_per_tile, groups = 1, 4 if resident else 8
        elif resident and len(coordinates) <= 16:
            rows_per_tile, groups = 4, 2
    l = lowerer
    def row_block(height, blocks, row_start, columns, first_column, iterations, partial):
        body, inner = [], []
        bi = l.value('i64')
        vi = l.value('i64')
        def add(code, a, n):
            return l.binary(code,'add',a,l.const(code,n)) if n else a
        row = add(body,l.binary(body,'mul',bi,l.const(body,height)),row_start)
        base = l.binary(inner,'mul',vi,l.const(inner,lanes*columns))
        base = add(inner,base,first_column)
        one=l.const(inner,1)
        count=l.binary(inner,'sub',l.const(inner,n),base) if partial else l.const(inner,lanes)
        active=l.emit(inner,'arm_f64_predicate','vpred64',count)
        cells=[(y,x) for y in range(height) for x in range(columns)]
        loaded={}
        def fetch(y,x):
            key=y,x
            if key not in loaded:
                column=add(inner,base,x)
                addr=l.view_offset(source,(add(inner,row,y),column),inner)
                loaded[key]=l.emit(inner,'arm_f64_load','vf64',active,addr,one,input=l.inputs[source],contiguous=True)
            return loaded[key]
        @lru_cache(None)
        def values(node):
            if node in origins:
                dy,dx=origins[node]
                result=[]
                for y,x in cells:
                    value=fetch(y+dy,x*lanes+dx)
                    result.append(value)
                return result
            if not node.shape:
                if local_coefficients and node.op in ('index', 'input', 'const'):
                    # Load simple coefficients where all cells consume them.
                    # Expensive scalar expressions remain in the prologue.
                    scalar = l.expression(node, (), inner, {})
                    vector = l.emit(inner, 'arm_f64_splat', 'vf64', scalar)
                    return [vector] * len(cells)
                return [l.vector(node,(),active,inner,{},True)]*len(cells)
            args=[values(a) for a in node.args]
            if node.op=='fma':
                args=[args[2],args[0],args[1]]
            return [l.emit(inner,'arm_f64_'+node.op,'vf64',active,*v) for v in zip(*args)]
        results=values(out)
        stride=(l.emit(inner,'stride','i64',slot=l.output_stride_slots[output_id])
                    if l.schedule.output_layout=='strided' else l.const(inner,n))
        for (y,x),v in zip(cells,results):
            dest=l.binary(inner,'add',l.binary(inner,'mul',add(inner,row,y),stride),add(inner,base,x*lanes))
            inner.append(Instruction('arm_f64_store',args=(active,dest,one,v),attrs=dict(output=output_id,contiguous=True)))
        body.append(Instruction('for',attrs=dict(iv=vi,extent=iterations),body=inner))
        return Instruction('for',attrs=dict(iv=bi,extent=blocks),body=body)
    code=[]
    width=groups*lanes
    for height,blocks,first_row in [(rows_per_tile,m//rows_per_tile,0),(1,m%rows_per_tile,m-m%rows_per_tile)]:
        if not blocks:
            continue
        bulk=n//width
        if bulk:
            code.append(row_block(height,blocks,first_row,groups,0,bulk,False))
        for x in range(bulk*width,n,lanes):
            code.append(row_block(height,blocks,first_row,1,x,1,x+lanes>n))
    return code
