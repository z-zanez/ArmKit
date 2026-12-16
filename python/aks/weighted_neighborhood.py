"""Affine weighted neighborhoods with explicit relaxed arithmetic.
"""
from collections import defaultdict
from dataclasses import replace
from .access_analysis import AccessAnalysis
from .arm import ArmViewLowerer
from .lowering import Instruction, Lowerer
from .schedule import Schedule
from .transforms import common_subexpressions
from .cache_locality import private_l2_bytes
from .scoped_math import weighted_terms


def linear_terms(node):
    terms = weighted_terms(node, distribute=True)
    if not terms:
        raise NotImplementedError('requires a sum of scalar-weighted affine input views')
    return terms


def _mixed_ring_fits(bands, rows, width, lanes, cache):
    """A well occupied vertical band can retain outstanding rows across tile boundaries."""
    if not cache or rows < 2 * lanes:
        return False
    low, high = min(map(min, bands.values())), max(map(max, bands.values()))
    taps = high - low + 1
    if 4 * taps < 3 * lanes or taps > lanes:
        return False
    dense = [group for group in bands.values() if len(group) > 1]
    if not dense or len(dense) == len(bands) or any(len(group) != taps for group in dense):
        return False
    column_span = max(bands) - min(bands)
    return 8 * (rows + taps - 1) * (2 * width + column_span) <= cache // 2


def preferred_outer_product(kernel, target, *, workers=1):
    if (len(kernel.outputs) != 1 or len(kernel.outputs[0].shape) != 2
            or kernel.outputs[0].dtype.value != 'f64' or target.sme_bits != 512
            or target.sve_bits != target.sme_bits
            or not {'sme', 'sme-f64f64', 'sme-fa64'}.issubset(target.features)):
        return None
    m, n = kernel.outputs[0].shape
    lanes = target.sme_bits // 64
    if m < lanes or n < lanes or m % lanes or n % lanes:
        return None
    analysis = AccessAnalysis()
    bands = defaultdict(set)
    source = None
    for _, node in weighted_terms(kernel.outputs[0], distribute=False):
        view = analysis.view(node)
        if (node.shape != (m, n) or view is None or view.leaf.op != 'input' or len(view.leaf.shape) != 2
                or any(a.input_axis != i or a.multiplier != 1 for i, a in enumerate(view.axes))
                or (source is not None and view.leaf != source)):
            return None
        source = view.leaf
        y, x = view.origin
        bands[x].add(y)
    if len(bands) < 2 or max(map(len, bands.values())) < 2:
        return None
    cache = private_l2_bytes(target)
    footprint = 8 * (source.shape[0] * source.shape[1] + m * n)
    resident = bool(cache and footprint <= cache // 2)
    # Each worker revisits its own output rows and their translated input halo.
    # Full-grid residency still determines traversal order.
    rows = min(m, lanes * ((m + workers * lanes - 1) // (workers * lanes)))
    input_rows = min(source.shape[0], rows + max(map(max, bands.values())) - min(map(min, bands.values())))
    worker_bytes = 8 * (input_rows * source.shape[1] + rows * n)
    # The host can partition before compilation or ask ArmKit to partition.
    # The translated input rows and output bytes per worker govern reuse in both cases.
    strip_resident = m >= workers and cache and worker_bytes <= 3 * cache // 4
    columns = next(k for k in range(lanes, 0, -1) if n % (lanes*k) == 0)
    # A narrow horizontal span can reuse adjacent vector loads across one
    # output panel. The working set is two neighboring column panels, even
    # when a complete row stripe no longer fits comfortably in private L2.
    span = max(bands) - min(bands)
    panel_bytes = 8 * input_rows * (2 * columns * lanes + span)
    # In a column sweep only the current and next input panels need to coexist
    # with dirty output rows. A full-width copy of the input is unnecessary.
    output_and_panels = 8 * rows * n + panel_bytes
    local_sweep = bool(cache and output_and_panels <= cache and panel_bytes <= cache // 2)
    panel_resident = (cache and span <= 2
                      and (worker_bytes <= cache or local_sweep) and panel_bytes <= cache // 2)
    vertical_span = max(map(max,bands.values())) - min(map(min,bands.values())) + 1
    short_mixed = (cache and rows >= 2*lanes and span < lanes
                   and 1 < vertical_span <= 1+lanes//2 and any(len(g)==1 for g in bands.values())
                   and all(len(g) in (1, vertical_span) for g in bands.values())
                   and (worker_bytes <= cache or local_sweep) and panel_bytes <= cache//2)
    if not (resident or strip_resident or panel_resident or short_mixed) and 2 * sum(map(len, bands.values())) <= lanes * len(bands):
        if (workers == 1 and not local_sweep) or not _mixed_ring_fits(bands, rows, columns*lanes, lanes, cache):
            return None
    return Schedule(matrix_engine='sme', tile=(lanes, columns*lanes, 1), math_mode='fast',
                    tile_order='column-major' if resident else 'row-major')


class WeightedNeighborhoodLowerer(ArmViewLowerer):
    def __init__(self, kernel, schedule, target):
        target.require('sve', 'sme', 'sme-f64f64', 'sme-fa64')
        if target.sve_bits != 512 or target.sme_bits != 512 or len(kernel.outputs) != 1:
            raise NotImplementedError('requires one output and 512-bit vectors')
        super().__init__(common_subexpressions(kernel), Schedule())
        self.schedule, self.target, self.hybrid = schedule, target, True
        if schedule.math_mode != "fast":
            raise NotImplementedError("outer-product neighborhoods require math_mode=fast")
        expected = Schedule(matrix_engine="sme", tile=schedule.tile,
                            math_mode="fast", output_layout=schedule.output_layout,
                            tile_order=schedule.tile_order)
        if (schedule != expected or schedule.tile[0] != 8 or schedule.tile[2] != 1
                or schedule.tile[1] not in range(8,65,8)):
            raise NotImplementedError("requires serial affine-neighborhood tiling")
        self.output = self.kernel.outputs[0]
        if self.output.dtype.value != 'f64' or len(self.output.shape) != 2:
            raise NotImplementedError('requires a two-dimensional FP64 expression')
        self.m, self.n = self.output.shape
        self.width = min(8, max(1, schedule.tile[1]//8))
        if self.m%8 or self.n%(8*self.width):
            raise NotImplementedError('requires complete matrix tiles')
        analysis, source = AccessAnalysis(), None
        self.groups = defaultdict(dict)
        for coefficient, node in linear_terms(self.output):
            view = analysis.view(node)
            if view is None or len(view.leaf.shape) != 2 or node.shape != self.output.shape:
                raise NotImplementedError('requires rank-preserving views of one source')
            if any(a.input_axis != i or a.multiplier != 1 for i,a in enumerate(view.axes)):
                raise NotImplementedError('requires translated, unit-step views')
            if source is None: source = view.leaf
            if source != view.leaf: raise NotImplementedError('multiple source fields')
            y, x = view.origin
            old = self.groups[x].get(y)
            self.groups[x][y] = coefficient if old is None else old + coefficient
        self.reuse = max(self.groups)-min(self.groups) <= 2
        self.source = source
        cache=private_l2_bytes(target)
        footprint=8*(source.shape[0]*source.shape[1]+self.m*self.n)
        self.resident = bool(cache and footprint <= cache//2)
        self.prefetch=bool(cache and footprint>cache//2)
        # Reuse adjacent vectors for dense horizontal neighborhoods outside L2.
        span = max(self.groups) - min(self.groups)
        dense = all(len(rows) == span + 1 for rows in self.groups.values()) and len(self.groups) == span+1
        self.dense_reuse = dense and 2 < span < 8
        self.reuse |= bool(self.prefetch and self.dense_reuse)
        self.ylo = min(y for group in self.groups.values() for y in group)
        self.yhi = max(y for group in self.groups.values() for y in group)
        # A vertical strip can keep all unfinished rows in the eight ZA lanes.
        # Limit the column sweep to working sets that fit in private L2.
        # A rolling column sweep needs two active panels, even if the full
        # output strip is wider than private L2.
        panel_bytes = 8 * (self.m + self.yhi - self.ylo) * (2 * self.width * 8 + span)
        aligned_bands = dense and self.yhi - self.ylo == span
        fits = (self.dense_reuse and cache and footprint <= cache
                or aligned_bands and cache and panel_bytes <= cache // 2)
        self.rolling = (fits and self.m > 8
                        and self.yhi - self.ylo < 8
                        and all(len(g) == self.yhi - self.ylo + 1 for g in self.groups.values()))
        # Stream ahead only if two source bands and one dirty output band fill
        # private L2 even without counting the halo. Otherwise retain the
        # shorter lead. Wide tap spans already do more arithmetic per load.
        tile_rows = 8
        band_bytes = 8 * tile_rows * (2 * source.shape[1] + self.n)
        self.stream_rows = bool(
            self.dense_reuse and 2 * span <= target.sve_bits // 64
            and cache and band_bytes >= cache
            and self.m >= 2 * tile_rows and schedule.tile_order == 'row-major'
            and self.n > self.width * 8
        )
        # A long vertical band and isolated row taps can use the same ring.
        # Each source row visits one column panel; cache capacity is local to
        # that sweep even when the complete output row is too wide for L2.
        self.mixed_ring = _mixed_ring_fits(self.groups, self.m, self.width*8, 8, cache)
        # A band that exceeds the prefetch threshold can still fit in a
        # worker's private L2. Short supports then reuse data on demand.
        lanes = target.sme_bits // 64
        taps = self.yhi - self.ylo + 1
        cached_band = (cache and cache // 2 < footprint <= 3 * cache // 4
                       and self.m >= 2 * lanes and self.n > self.width * lanes
                       and span < lanes and 2 * (taps - 1) <= lanes)
        # Occupied vertical lanes supply a band of partial rows. Isolated
        # offsets can feed those same ZA tiles with a single-row predicate.
        # Sparse bands of short vertical extent can share the rolling ZA
        # rows. Keep the shorter supports inside a half-cache reuse budget.
        short_panel = (cache and self.m >= 2*lanes and self.n > self.width*lanes
                       and span < lanes and 1 < taps <= 1+lanes//2
                       and footprint <= cache and panel_bytes <= cache//2
                       and (2*taps >= lanes or 2*8*self.m*self.n <= cache//2))
        self.direct_ring = bool((cached_band and 2*taps >= lanes or short_panel)
                                and any(len(g)==1 for g in self.groups.values())
                                and any(len(g)==taps for g in self.groups.values())
                                and all(len(g) in (1,taps) for g in self.groups.values()))
        if (cached_band and aligned_bands and not self.dense_reuse) or self.direct_ring:
            self.prefetch = False
        self.reuse |= self.direct_ring
        self.mixed_ring |= self.direct_ring
        self.rolling |= self.mixed_ring
        # Splitting a sparse subtotal relieves vector dependency pressure
        # while the source and destination strip share private L2.
        self.split_sparse = self.mixed_ring and footprint <= 3 * cache // 4
        for group in self.groups.values():
            if len(group) != max(group)-min(group)+1:
                raise NotImplementedError('noncontiguous coefficient support')
        # A shifted bank is useful on the rolling path if coefficients and
        # their selections fit alongside the source windows and shifted operands.
        vector_registers = 32
        self.register_coefficients = (self.rolling and all(len(g) > 1 for g in self.groups.values())
                                      and 3*self.width + 2*len(self.groups) <= vector_registers)
        # Short vertical reductions may issue isolated taps directly to ZA while
        # the output stripe fits in private cache. The largest strip still leaves
        # half of L2 available for source data and coefficient windows.
        self.direct_short = bool(not self.rolling and self.m >= 2*lanes
                                 and 1 < taps <= lanes//2 and 0 < 8*self.m*self.n <= cache//2
                                 and any(len(g)==1 for g in self.groups.values())
                                 and any(len(g)==taps for g in self.groups.values())
                                 and all(len(g) in (1,taps) for g in self.groups.values()))
        self.register_coefficients |= self.direct_short
        self.bounded_shifts = self.resident and self.dense_reuse and self.width > 1
        # Sharing a vector between its closest translated loads reduces input
        # traffic. More shifts compete with arithmetic for vector issue slots.
        # Bound the source window and coefficient banks by available registers.
        singletons = sum(len(group) == 1 for group in self.groups.values())
        self.mixed_windows = bool(self.m >= 2*lanes and 0 < 8*self.m*self.n <= cache//2
                                  and singletons > 2*max(1,lanes//8) and singletons < len(self.groups)
                                  and 1 < taps <= lanes and 2*self.width + 2*len(self.groups) + taps <= vector_registers
                                  and all(len(group) in (1,taps) for group in self.groups.values()))
        if self.mixed_windows:
            self.reuse = self.direct_ring = self.mixed_ring = self.rolling = True
            self.register_coefficients = self.bounded_shifts = True
        self.prologue, self.scalar_cache, self.tables = [], {}, {}
        self.sparse = defaultdict(list)
        for x, group in sorted(self.groups.items()):
            if len(group)==1:
                y, coefficient = next(iter(group.items()))
                self.sparse[y].append((x,coefficient))
                continue
            low, high = min(group), max(group)
            if self.register_coefficients:
                base = self.reserve_workspace(64, pinned=True)
                for lane in range(8):
                    coefficient = group.get(low + lane)
                    value = self.const(self.prologue, 0, 'f64') if coefficient is None else self.scalar(coefficient)
                    offset = self.workspace_base(self.prologue, base, addend=lane*8)
                    self.prologue.append(Instruction('workspace_store', args=(offset, value)))
                pg = self.emit(self.prologue, 'arm_f64_all_true', 'vpred64')
                offset = self.workspace_base(self.prologue, base, unit=8)
                coefficients = self.emit(self.prologue, 'arm_f64_panel_load', 'vf64', pg, offset)
                self.tables[x] = (coefficients, low, high)
                continue
            length = 16 if self.rolling else 14+high-low+1
            base = self.reserve_workspace(length*8,pinned=True)
            self.tables[x] = (base,low,high)
            for i in range(length):
                # Two copies yield a contiguous coefficient vector at every phase.
                y = low + (-i % 8) if self.rolling else high-(i-7)
                coefficient = group.get(y)
                value = self.const(self.prologue,0,'f64') if coefficient is None else self.scalar(coefficient)
                offset = self.workspace_base(self.prologue,base,addend=i*8)
                self.prologue.append(Instruction('workspace_store',args=(offset,value)))

    def scalar(self, node):
        if node not in self.scalar_cache:
            self.scalar_cache[node] = self.expression(node,(),self.prologue,{})
        return self.scalar_cache[node]

    def pointer(self, body, y, x, output=False):
        if output and self.schedule.output_layout == 'contiguous':
            sy, sx = self.const(body,self.n), self.const(body,1)
        else:
            slot = self.stride_count if output else self.strides[self.source]
            sy = self.emit(body,'stride','i64',slot=slot)
            sx = self.emit(body,'stride','i64',slot=slot+1)
        return self.binary(body,'add',self.binary(body,'mul',y,sy),self.binary(body,'mul',x,sx))

    def lower(self):
        body, columns, rows, compute = [], [], [], []
        column, row, step = self.value('i64'), self.value('i64'), self.value('i64')
        first = self.binary(columns,'mul',column,self.const(columns,self.width*8))
        begin = self.binary(rows,'mul',row,self.const(rows,8))
        s = self.binary(compute,'add',step,self.const(compute,self.ylo))
        source_row = self.binary(compute,'add',begin,s)
        pg = self.emit(body,'arm_f64_all_true','vpred64')
        ones = self.emit(body,'arm_f64_splat','vf64',self.const(body,1,'f64'))
        rows.append(Instruction('arm_za_zero'))
        if self.rolling:
            # Fully overwrite reused accumulator rows, including any NaNs.
            lane = self.emit(compute, 'rem', 'i64', step, self.const(compute, 8))
            phase = self.binary(compute, 'sub', self.const(compute, 8), lane)
            if self.sparse:
                # Sparse subtotals already use the vector pipeline. Keep the
                # inactive-lane ZA load for its independent execution resources.
                empty = self.emit(body, 'arm_f64_predicate', 'vpred64', self.const(body, 0))
                for tile in range(self.width):
                    compute.append(Instruction('arm_f64_za_pack_load', args=(empty, lane, self.const(compute, 0)),
                                               attrs={'tile': tile, 'input': self.inputs[self.source]}))
            else:
                clears = []
                for tile in range(self.width):
                    clears.append(Instruction('arm_f64_za_clear_row', args=(pg, lane), attrs={'tile': tile}))
                # A row born beyond the output domain has no consumer.
                live = self.binary(compute, 'lt', step, self.const(compute, self.m), 'bool')
                compute.append(Instruction('if', args=(live,), body=clears))
        anchors=[]
        anchor_x = min(self.groups) if self.stream_rows else sorted(self.groups)[len(self.groups)//2]
        if self.prefetch:
            hints=[]
            future=self.binary(compute,'add',source_row,self.const(compute,2 if self.stream_rows else 1))
            inside=self.binary(compute,'lt',future,self.const(compute,self.source.shape[0]),'bool')
            for tile in range(self.width):
                pos=self.binary(hints,'add',first,self.const(hints,anchor_x+tile*8))
                offset=self.pointer(hints,future,pos)
                hints.append(Instruction('arm_f64_prefetch',args=(offset,),attrs={'input':self.inputs[self.source]}))
            compute.append(Instruction('if',args=(inside,),body=hints))
        # Request destination lines while the corresponding ZA rows accumulate.
        # Only full, contiguous output tiles take this guarded path.
        if self.prefetch and self.dense_reuse:
            hints = []
            output_row = self.binary(compute, 'add', begin, step)
            in_tile = self.binary(compute, 'lt', step, self.const(compute, 8), 'bool')
            lookahead = self.width * 8 if self.stream_rows else 0
            if lookahead:
                has_next = self.binary(compute, 'lt', first, self.const(compute, self.n - lookahead), 'bool')
                in_tile = self.binary(compute, 'and', in_tile, has_next, 'bool')
            for tile in range(self.width):
                column_offset = self.binary(hints, 'add', first, self.const(hints, tile * 8 + lookahead))
                offset = self.pointer(hints, output_row, column_offset, True)
                hints.append(Instruction('arm_f64_prefetch', args=(offset,), attrs={'output': 0}))
            compute.append(Instruction('if', args=(in_tile,), body=hints))
        if self.bounded_shifts or self.reuse or (self.rolling and not self.mixed_ring):
            for tile in range(self.width):
                pos=self.binary(compute,'add',first,self.const(compute,anchor_x+tile*8))
                offset=self.pointer(compute,source_row,pos)
                anchors.append(self.emit(compute,'arm_f64_load','vf64',pg,offset,self.const(compute,1),
                                         input=self.inputs[self.source],contiguous=True))
        if self.stream_rows:
            # One extra vector supplies the right edge of every shifted window.
            # Only the first halo lanes are valid on the last tile of a row.
            halo = max(self.groups) - anchor_x
            active = self.emit(compute, 'arm_f64_range', 'vpred64', self.const(compute, 0),
                               self.const(compute, halo))
            pos = self.binary(compute, 'add', first, self.const(compute, anchor_x + self.width * 8))
            offset = self.pointer(compute, source_row, pos)
            anchors.append(self.emit(compute, 'arm_f64_load', 'vf64', active, offset,
                                     self.const(compute, 1), input=self.inputs[self.source], contiguous=True))

        # Each additional shifted column shares anchors but occupies the
        # vector issue slots. Reserve half the lanes for direct loads.
        shift_budget = max(1,self.target.sme_bits//64//(8 if self.mixed_windows else 4))
        adjacent = sorted(self.groups, key=lambda x: (abs(x-anchor_x),x))[:1+2*shift_budget]
        def load(block,x,tile):
            shift=x-anchor_x
            if anchors and shift==0:
                return anchors[tile]
            if anchors and (not self.bounded_shifts or x in adjacent) and -8 < shift < 0 and tile>0:
                return self.emit(block,'arm_f64_shift','vf64',anchors[tile-1],anchors[tile],shift=8+shift)
            if anchors and (not self.bounded_shifts or x in adjacent) and 0 < shift < 8 and tile+1<len(anchors):
                return self.emit(block,'arm_f64_shift','vf64',anchors[tile],anchors[tile+1],shift=shift)
            pos=self.binary(block,'add',first,self.const(block,x+tile*8))
            offset=self.pointer(block,source_row,pos)
            return self.emit(block,'arm_f64_load','vf64',pg,offset,self.const(block,1),
                             input=self.inputs[self.source],contiguous=True)

        # Mixed scalar and matrix bands compete for vector registers when
        # shifted source vectors cannot already be reused.
        prefix_mask = bool(self.resident and self.sparse and self.tables and not self.reuse)
        order = sorted(self.tables, key=lambda x: (x not in adjacent, x!=anchor_x, x)) if self.bounded_shifts else self.tables
        for x in order:
            base,low,high = self.tables[x]
            if self.rolling:
                if self.register_coefficients:
                    coefficients = self.emit(compute, 'arm_f64_coefficients', 'vf64', base, step, rolling=True)
                else:
                    addr = self.binary(compute, 'add', self.workspace_base(compute, base, unit=8), phase)
                    coefficients = self.emit(compute, 'arm_f64_panel_load', 'vf64', pg, addr)
                for tile in range(self.width):
                    value = load(compute, x, tile)
                    compute.append(Instruction('arm_f64_mopa',args=(pg,pg,coefficients,value),attrs={'tile':tile}))
                continue
            first_live = self.binary(compute,'sub',s,self.const(compute,high))
            last_live = self.binary(compute,'add',self.binary(compute,'sub',s,self.const(compute,low)),self.const(compute,1))
            mask = self.emit(compute,'arm_f64_range','vpred64',first_live,last_live,
                             prefix_mask=prefix_mask)
            # Only execute tables that have a live row. This also bounds table loads.
            live_a = self.binary(compute,'gt',last_live,self.const(compute,0),'bool')
            live_b = self.binary(compute,'lt',first_live,self.const(compute,8),'bool')
            live = self.binary(compute,'and',live_a,live_b,'bool')
            block=[]
            if self.register_coefficients:
                offset=self.binary(block,'sub',s,self.const(block,low))
                coefficients=self.emit(block,'arm_f64_coefficients','vf64',base,offset,rolling=False)
            else:
                address=self.binary(block,'sub',self.const(block,7+high),s)
                address=self.binary(block,'add',self.workspace_base(block,base,unit=8),address)
                coefficients=self.emit(block,'arm_f64_panel_load','vf64',pg,address)
            for tile in range(self.width):
                value=load(block,x,tile)
                block.append(Instruction('arm_f64_mopa',args=(mask,pg,coefficients,value),attrs={'tile':tile}))
            compute.append(Instruction('if',args=(live,),body=block))
        for y,group in self.sparse.items():
            which=self.binary(compute,'sub',s,self.const(compute,y))
            begin_live=self.binary(compute,'ge',which,self.const(compute,0),'bool')
            end_live=self.binary(compute,'lt',which,self.const(compute,self.m if self.mixed_ring else 8),'bool')
            live=self.binary(compute,'and',begin_live,end_live,'bool')
            block=[]
            if self.mixed_ring:
                which=self.emit(block,'rem','i64',which,self.const(block,8))
            mask=self.emit(block,'arm_f64_range','vpred64',which,self.binary(block,'add',which,self.const(block,1)),
                           prefix_mask=prefix_mask)
            # With one or two taps, direct outer products avoid forming an SVE
            # subtotal. Longer chains can overlap across independent ZA tiles.
            resident_mixed = self.resident and bool(self.tables)
            direct = (resident_mixed and len(group) <= 2
                      or self.direct_ring and 2 * len(group) <= self.target.sme_bits // 64)
            interleave = (resident_mixed or self.split_sparse) and 4 < len(group) <= 8
            # Send one of each three sparse contributions directly to ZA.
            # The other two share a vector FMA chain while ZA is accumulating.
            split_issue = self.split_sparse and interleave
            if self.direct_short:
                direct, interleave, split_issue = True, True, False
            batch = min(self.width, 4) if direct or interleave else 1
            coefficients = {x: self.emit(body, 'arm_f64_splat', 'vf64', self.scalar(c))
                            for x, c in group} if direct or interleave else {}
            for start in range(0, self.width, batch):
                tiles = range(start, min(start + batch, self.width))
                partials = {}
                for tap, (x, c) in enumerate(group):
                    outer = direct or (split_issue and tap % 3 == 0)
                    for tile in tiles:
                        value = load(block, x, tile)
                        coefficient = (coefficients[x] if coefficients else
                                       self.emit(block, 'arm_f64_splat', 'vf64', self.scalar(c)))
                        if outer:
                            block.append(Instruction('arm_f64_mopa', args=(mask, pg, coefficient, value),
                                                     attrs={'tile': tile}))
                            continue
                        if tile in partials:
                            partials[tile] = self.emit(block, 'arm_f64_fma', 'vf64', pg, partials[tile],
                                                       coefficient, value, streaming=True)
                        else:
                            partials[tile] = self.emit(block, 'arm_f64_mul', 'vf64', pg, coefficient, value)
                for tile, total in partials.items():
                    block.append(Instruction('arm_f64_mopa', args=(mask, pg, ones, total), attrs={'tile': tile}))
            compute.append(Instruction('if',args=(live,),body=block))
        finished=self.binary(compute,'sub',s,self.const(compute,self.yhi))
        ready=self.binary(compute,'ge',finished,self.const(compute,0),'bool')
        stores=[]
        output_row=self.binary(stores,'add',begin,finished)
        for tile in range(self.width):
            pos=self.binary(stores,'add',first,self.const(stores,tile*8))
            offset=self.pointer(stores,output_row,pos,True)
            stores.append(Instruction('arm_f64_za_store_output',args=(pg,finished,offset),attrs={'tile':tile,'output':0}))
        compute.append(Instruction('if',args=(ready,),body=stores))
        height = self.m if self.rolling else 8
        rows.append(Instruction('for',attrs=dict(iv=step,extent=height+self.yhi-self.ylo,unroll=False),body=compute))
        if self.schedule.tile_order=='column-major':
            columns.append(Instruction('for',attrs=dict(iv=row,extent=self.m//height),body=rows))
            body.append(Instruction('for',attrs=dict(iv=column,extent=self.n//(self.width*8)),body=columns))
        else:
            body.append(Instruction('for',attrs=dict(iv=row,extent=self.m//height),body=[
                Instruction('for',attrs=dict(iv=column,extent=self.n//(self.width*8)),body=columns+rows)]))
        output_slot = self.stride_count
        alternate = self.make_program(self.prologue+body)
        guard=[]
        stride=self.emit(guard,'stride','i64',slot=self.strides[self.source]+1)
        condition=self.binary(guard,'eq',stride,self.const(guard,1),'bool')
        if self.schedule.output_layout=='strided':
            stride=self.emit(guard,'stride','i64',slot=output_slot+1)
            direct=self.binary(guard,'eq',stride,self.const(guard,1),'bool')
            condition=self.binary(guard,'and',condition,direct,'bool')
        opposite=self.emit(guard,'logical_not','bool',condition)
        scalar=Lowerer(self.kernel,Schedule(output_layout=self.schedule.output_layout))
        scalar.counter=self.counter
        fallback=replace(scalar.lower(),schedule=self.schedule)
        from .guarded_program import guarded_program
        return guarded_program(fallback,alternate,guard,condition,opposite)
