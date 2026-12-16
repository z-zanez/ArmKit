"""Explicit FP64 SME products with full-K, ordered fused accumulation."""
from .arm import ArmViewLowerer
from .lowering import Instruction
from .schedule import Schedule
from .transforms import common_subexpressions


class FP64SMELowerer(ArmViewLowerer):
    def __init__(self, kernel, schedule, target):
        target.require('sme', 'sve', 'sve2', 'sme-f64f64')
        if not target.sme_bits or not target.sve_bits:
            raise ValueError('FP64 SME requires verified ordinary and streaming vector lengths')
        if schedule.za_pack != schedule.streaming_packing:
            raise NotImplementedError('FP64 ZA packing requires coalesced streaming preparation')
        if schedule.streaming_packing:
            target.require('sme-fa64')
            if target.sve_bits != target.sme_bits:
                raise ValueError('FP64 streaming preparation requires matching vector lengths')
        self.lanes = target.sme_bits//64
        self.pack_lanes = target.sve_bits//64
        bm, bn, _ = schedule.tile
        if bm % self.lanes or bn % self.lanes or not 1 <= (bm//self.lanes)*(bn//self.lanes) <= 8:
            raise ValueError('FP64 SME tile requires vector-multiple rows/columns and at most eight ZA tiles')
        expected = Schedule(matrix_engine='sme', tile=schedule.tile,
                            output_layout=schedule.output_layout, tile_order=schedule.tile_order,
                            direct_rhs=schedule.direct_rhs, packed_layout=schedule.packed_layout,
                            reduction_unroll=schedule.reduction_unroll, load_ahead=schedule.load_ahead,
                            k_pipeline=schedule.k_pipeline, tile_group=schedule.tile_group,
                            za_pack=schedule.za_pack, streaming_packing=schedule.streaming_packing)
        if schedule != expected:
            raise NotImplementedError('FP64 SME supports ordered fused serial matrix scheduling')
        if (len(kernel.outputs) != 1 or kernel.outputs[0].op != 'matmul'
                or sum(n.op == 'matmul' for n in kernel.nodes) != 1
                or any(n.dtype.value != 'f64' or n.op not in {'input','index','transpose','matmul'}
                       for n in kernel.nodes)):
            raise NotImplementedError('FP64 SME requires one plain product of input views')
        super().__init__(common_subexpressions(kernel), Schedule())
        self.schedule = schedule
        self.dot = self.kernel.outputs[0]
        self.m, self.n = self.dot.shape
        self.k = self.dot.args[0].shape[1]
        for operand in self.dot.args:
            self.view(operand)
        self.b_base = ((self.m+self.lanes-1)//self.lanes)*self.k*self.lanes
        self.size = (self.b_base + ((self.n+self.lanes-1)//self.lanes)*self.k*self.lanes)*8

    def packed_offset(self, body, panel, kk, base):
        axis = 0 if base == 0 else 1
        width = self.schedule.tile[axis]//self.lanes
        if self.schedule.packed_layout == 'tile-interleaved' and width > 1:
            # Adjacent tile vectors share a K position; compact the last group.
            panels = ((self.m,self.n)[axis]+self.lanes-1)//self.lanes
            start = self.binary(body,'mul',self.binary(body,'idiv',panel,self.const(body,width)),
                                self.const(body,width))
            active = self.minimum(body,self.const(body,width),
                                  self.binary(body,'sub',self.const(body,panels),start))
            words = self.binary(body,'add',self.binary(body,'mul',start,self.const(body,self.k)),
                                self.binary(body,'mul',kk,active))
            words = self.binary(body,'add',words,self.binary(body,'sub',panel,start))
        else:
            words = self.binary(body,'add',self.binary(body,'mul',panel,self.const(body,self.k)),kk)
        address = self.workspace_base(body,base*8,unit=8) if self.k else self.const(body,base)
        return self.binary(body,'add',address,
                           self.binary(body,'mul',words,self.const(body,self.lanes)))

    def pack(self, operand, axis, base):
        fallback = self.pack_vectors(operand, axis, base)
        if self.schedule.streaming_packing:
            from .fp64_streaming_preparation import pack
            return pack(self, operand, axis, base, fallback)
        return fallback

    def pack_vectors(self, operand, axis, base):
        if self.schedule.packed_layout == 'tile-interleaved' and self.schedule.tile[axis] > self.lanes:
            return self.pack_interleaved(operand,axis,base)
        outer, inner, guard = [], [], []
        panel, kk = self.value('i64'), self.value('i64')
        start = self.binary(outer,'mul',panel,self.const(outer,self.lanes))
        stride = self.view_stride(operand,axis,guard)
        contiguous = self.binary(guard,'eq',stride,self.const(guard,1),'bool')
        other = self.emit(guard,'logical_not','bool',contiguous)
        position = self.packed_offset(inner,panel,kk,base)
        leaf,_ = self.view(operand)
        # Packing runs outside streaming mode; SVE and SME widths may differ.
        for part in range(0,self.lanes,self.pack_lanes):
            offset = self.binary(outer,'add',start,self.const(outer,part))
            count = self.binary(outer,'sub',self.const(outer,operand.shape[axis]),offset)
            count = self.minimum(outer,count,self.const(outer,min(self.pack_lanes,self.lanes-part)))
            predicate = self.emit(outer,'arm_f64_predicate','vpred64',count)
            valid = self.binary(outer,'lt',offset,self.const(outer,operand.shape[axis]),'bool')
            safe = self.emit(outer,'select','i64',valid,offset,self.const(outer,0))
            indices = (safe,kk) if axis == 0 else (kk,safe)
            address = self.view_offset(operand,indices,inner)
            destination = self.binary(inner,'add',position,self.const(inner,part))
            for condition, direct in ((contiguous,True),(other,False)):
                load = []
                vector = self.emit(load,'arm_f64_load','vf64',predicate,address,stride,
                                   input=self.inputs[leaf],contiguous=direct)
                load.append(Instruction('arm_f64_panel_store',args=(predicate,destination,vector)))
                inner.append(Instruction('if',args=(condition,),body=load))
        outer.append(Instruction('for',attrs=dict(iv=kk,extent=self.k),body=inner))
        return guard + [Instruction('for',attrs=dict(iv=panel,extent=(operand.shape[axis]+self.lanes-1)//self.lanes),body=outer)]

    def pack_interleaved(self, operand, axis, base):
        width = self.schedule.tile[axis]//self.lanes
        panels = (operand.shape[axis]+self.lanes-1)//self.lanes
        guard, outer, inner = [], [], []
        group, kk = self.value('i64'), self.value('i64')
        first = self.binary(outer,'mul',group,self.const(outer,width))
        start = self.binary(outer,'mul',first,self.const(outer,self.lanes))
        stride = self.view_stride(operand,axis,guard)
        contiguous = self.binary(guard,'eq',stride,self.const(guard,1),'bool')
        other = self.emit(guard,'logical_not','bool',contiguous)
        origin = self.packed_offset(inner,first,kk,base)
        leaf,_ = self.view(operand)
        for index in range(width):
            panel_start = self.binary(outer,'add',start,self.const(outer,index*self.lanes))
            exists = self.binary(outer,'lt',panel_start,self.const(outer,operand.shape[axis]),'bool')
            vector = []
            for part in range(0,self.lanes,self.pack_lanes):
                coordinate = self.binary(outer,'add',panel_start,self.const(outer,part))
                count = self.minimum(outer,self.binary(outer,'sub',self.const(outer,operand.shape[axis]),coordinate),
                                     self.const(outer,min(self.pack_lanes,self.lanes-part)))
                valid = self.binary(outer,'lt',coordinate,self.const(outer,operand.shape[axis]),'bool')
                active = self.emit(outer,'select','i64',valid,count,self.const(outer,0))
                predicate = self.emit(outer,'arm_f64_predicate','vpred64',active)
                safe = self.emit(outer,'select','i64',valid,coordinate,self.const(outer,0))
                indices = (safe,kk) if axis == 0 else (kk,safe)
                address = self.view_offset(operand,indices,vector)
                destination = self.binary(vector,'add',origin,self.const(vector,index*self.lanes+part))
                for condition,direct in ((contiguous,True),(other,False)):
                    load = []
                    value = self.emit(load,'arm_f64_load','vf64',predicate,address,stride,
                                      input=self.inputs[leaf],contiguous=direct)
                    load.append(Instruction('arm_f64_panel_store',args=(predicate,destination,value)))
                    vector.append(Instruction('if',args=(condition,),body=load))
            # The compact last group has no storage for absent panels.
            inner.append(Instruction('if',args=(exists,),body=vector))
        outer.append(Instruction('for',attrs=dict(iv=kk,extent=self.k),body=inner))
        return guard + [Instruction('for',attrs=dict(iv=group,extent=(panels+width-1)//width),body=outer)]

    def axis(self, body, start, extent, tiles):
        info = []
        for tile in range(tiles):
            coordinate = self.binary(body,'add',start,self.const(body,tile*self.lanes))
            valid = self.binary(body,'lt',coordinate,self.const(body,extent),'bool')
            remaining = self.minimum(body,self.const(body,self.lanes),
                                     self.binary(body,'sub',self.const(body,extent),coordinate))
            active = self.emit(body,'select','i64',valid,remaining,self.const(body,0))
            predicate = self.emit(body,'arm_f64_predicate','vpred64',active)
            panel = self.binary(body,'idiv',coordinate,self.const(body,self.lanes))
            safe = self.emit(body,'select','i64',valid,panel,self.const(body,0))
            info.append((coordinate,active,predicate,safe))
        return info

    def load_operands(self, body, a_tiles, b_tiles, kk, *, direct_rhs=False):
        vectors = []
        for axis,(tiles,base) in enumerate(((a_tiles,0),(b_tiles,self.b_base))):
            current = []
            interleaved = (self.schedule.packed_layout == 'tile-interleaved' and len(tiles)>1
                           and not (direct_rhs and axis==1))
            if interleaved:
                origin = self.packed_offset(body,tiles[0][3],kk,base)
                panels = ((self.m,self.n)[axis]+self.lanes-1)//self.lanes
                last_width = (panels-1)%len(tiles)+1
            for index,(coordinate,active,predicate,panel) in enumerate(tiles):
                if direct_rhs and tiles is b_tiles:
                    operand = self.dot.args[1]
                    leaf,_ = self.view(operand)
                    valid = self.binary(body,'gt',active,self.const(body,0),'bool')
                    safe = self.emit(body,'select','i64',valid,coordinate,self.const(body,0))
                    position = self.view_offset(operand,(kk,safe),body)
                    current.append(self.emit(body,'arm_f64_load','vf64',predicate,position,
                                             self.const(body,1),input=self.inputs[leaf],contiguous=True))
                elif interleaved:
                    if index < last_width:
                        # Express adjacent vectors from one origin; final addressing is backend-dependent.
                        current.append(self.emit(body,'arm_f64_panel_load','vf64',predicate,origin,vnum=index))
                    else:
                        valid = self.binary(body,'gt',active,self.const(body,0),'bool')
                        offset = self.emit(body,'select','i64',valid,self.const(body,index*self.lanes),self.const(body,0))
                        position = self.binary(body,'add',origin,offset)
                        current.append(self.emit(body,'arm_f64_panel_load','vf64',predicate,position))
                else:
                    position = self.packed_offset(body,panel,kk,base)
                    current.append(self.emit(body,'arm_f64_panel_load','vf64',predicate,position))
            vectors.append(current)
        return vectors

    def accumulate(self, body, a_tiles, b_tiles, vectors, *, widths=None):
        for r,av in enumerate(vectors[0]):
            for c,bv in enumerate(vectors[1]):
                if widths is not None and (r*self.lanes >= widths[0] or c*self.lanes >= widths[1]):
                    continue
                # Keep full-grid tile indices, including when edge vectors are absent.
                body.append(Instruction('arm_f64_mopa',args=(a_tiles[r][2],b_tiles[c][2],av,bv),
                                        attrs=dict(tile=r*len(b_tiles)+c)))

    def product_step(self, body, a_tiles, b_tiles, kk, *, direct_rhs=False, widths=None):
        vectors = self.load_operands(body,a_tiles,b_tiles,kk,direct_rhs=direct_rhs)
        self.accumulate(body,a_tiles,b_tiles,vectors,widths=widths)

    def scheduled_reduction(self, body, a_tiles, b_tiles, *, direct_rhs=False, widths=None):
        def load(destination, kk):
            return self.load_operands(destination,a_tiles,b_tiles,kk,direct_rhs=direct_rhs)
        def compute(destination, vectors):
            self.accumulate(destination,a_tiles,b_tiles,vectors,widths=widths)
        if self.schedule.k_pipeline:
            from .sme_k_pipeline import pipeline
            pipeline(self,body,load,compute,'vf64',len(a_tiles),len(b_tiles),groups=self.k)
        else:
            from .sme_fp32_grid import ordered_unroll
            ordered_unroll(self,body,self.k,load,compute)

    def output_columns(self, columns, a_tiles, b_tiles, kk=None, widths=None):
        nc = self.schedule.tile[1]//self.lanes
        columns.append(Instruction('arm_za_zero'))
        scheduled = self.schedule.k_pipeline or self.schedule.reduction_unroll != 1

        def reduction(index=None, direct_rhs=False):
            body = []
            if scheduled:
                self.scheduled_reduction(body,a_tiles,b_tiles,direct_rhs=direct_rhs,widths=widths)
            else:
                inner = []
                if index is None:
                    index = self.value('i64')
                self.product_step(inner,a_tiles,b_tiles,index,direct_rhs=direct_rhs,widths=widths)
                body.append(Instruction('for',attrs=dict(iv=index,extent=self.k),body=inner))
            return body

        # Retain the original aligned emission and the qualified peeled emission.
        direct_first = self.schedule.direct_rhs and widths is not None
        packed = None if direct_first else reduction(kk)
        if self.schedule.direct_rhs:
            stride = self.view_stride(self.dot.args[1],1,columns)
            contiguous = self.binary(columns,'eq',stride,self.const(columns,1),'bool')
            other = self.emit(columns,'logical_not','bool',contiguous)
            direct = reduction(direct_rhs=True)
            if direct_first:
                packed = reduction()
            columns.append(Instruction('if',args=(contiguous,),body=direct))
            columns.append(Instruction('if',args=(other,),body=packed))
        else:
            columns.extend(packed)
        for r,(start,active,_,_) in enumerate(a_tiles):
            row_count = active if widths is None else min(self.lanes,max(0,widths[0]-r*self.lanes))
            if type(row_count) is int and row_count == 0:
                continue
            output,ri = [],self.value('i64')
            row = self.binary(output,'add',start,ri)
            for c,(col,count,predicate,_) in enumerate(b_tiles):
                column_count = count if widths is None else min(self.lanes,max(0,widths[1]-c*self.lanes))
                if type(column_count) is int and column_count == 0:
                    continue
                value = self.emit(output,'arm_f64_za_read','vf64',predicate,ri,tile=r*nc+c)
                if self.schedule.output_layout == 'strided':
                    sr = self.emit(output,'stride','i64',slot=self.stride_count)
                    sc = self.emit(output,'stride','i64',slot=self.stride_count+1)
                else:
                    sr,sc = self.const(output,self.n),self.const(output,1)
                if widths is None:
                    # Empty dynamic edge vectors must not form invalid pointers.
                    valid = self.binary(output,'lt',col,self.const(output,self.n),'bool')
                    safe = self.emit(output,'select','i64',valid,col,self.const(output,0))
                else:
                    safe = col
                position = self.binary(output,'add',self.binary(output,'mul',row,sr),
                                       self.binary(output,'mul',safe,sc))
                store = Instruction('arm_f64_store',args=(predicate,position,sc,value),
                                    attrs=dict(output=0,contiguous=True))
                if self.schedule.output_layout == 'contiguous':
                    output.append(store)
                else:
                    direct = self.binary(output,'eq',sc,self.const(output,1),'bool')
                    output.append(Instruction('if',args=(direct,),body=[store]))
                    indirect = self.emit(output,'logical_not','bool',direct)
                    scatter,lane = [],self.value('i64')
                    selected = self.emit(scatter,'arm_f64_predicate','vpred64',
                                         self.binary(scatter,'add',lane,self.const(scatter,1)))
                    scalar = self.emit(scatter,'arm_f64_extract','f64',selected,value)
                    address = self.binary(scatter,'add',position,self.binary(scatter,'mul',lane,sc))
                    scatter.append(Instruction('arm_f64_scalar_store',args=(address,scalar),attrs=dict(output=0)))
                    output.append(Instruction('if',args=(indirect,),body=[
                        Instruction('for',attrs=dict(iv=lane,extent=column_count),body=scatter)]))
            columns.append(Instruction('for',attrs=dict(iv=ri,extent=row_count,unroll=False),body=output))

    def static_axis(self, body, start, width, tiles):
        info = []
        for tile in range(tiles):
            coordinate = self.binary(body,'add',start,self.const(body,tile*self.lanes))
            count = min(self.lanes,max(0,width-tile*self.lanes))
            active = self.const(body,count)
            predicate = self.emit(body,'arm_f64_predicate','vpred64',active)
            panel = (self.binary(body,'idiv',coordinate,self.const(body,self.lanes))
                     if count else self.const(body,0))
            info.append((coordinate,active,predicate,panel))
        return info

    def edge_output_body(self):
        from .packing_tiles import rectangular_tiles

        bm,bn,_ = self.schedule.tile
        nr,nc = bm//self.lanes,bn//self.lanes
        body = []
        order = (1,0) if self.schedule.tile_order == 'column-major' else (0,1)

        def tile(destination, starts, sizes):
            a_tiles = self.static_axis(destination,starts[0],sizes[0],nr)
            b_tiles = self.static_axis(destination,starts[1],sizes[1],nc)
            self.output_columns(destination,a_tiles,b_tiles,widths=sizes)

        if self.schedule.tile_group:
            gm,gn = self.schedule.tile_group

            def group(destination, starts, sizes):
                rectangular_tiles(self,(sizes[0],sizes[1]),(bm,bn),order,destination,
                                  tile,(starts[0],starts[1]))

            rectangular_tiles(self,(self.m,self.n),(bm*gm,bn*gn),order,body,group)
        else:
            rectangular_tiles(self,(self.m,self.n),(bm,bn),order,body,tile)
        return body

    def output_body(self):
        if not self.m or not self.n:
            return []
        bm,bn,_ = self.schedule.tile
        if self.m % bm or self.n % bn:
            return self.edge_output_body()
        return self.uniform_output_body()

    def uniform_output_body(self):
        if not self.m or not self.n:
            return []
        bm,bn,_ = self.schedule.tile
        nr,nc = bm//self.lanes,bn//self.lanes
        rows,columns = [],[]
        im,jn,kk = self.value('i64'),self.value('i64'),self.value('i64')
        mi = self.binary(rows,'mul',im,self.const(rows,bm))
        nj = self.binary(columns,'mul',jn,self.const(columns,bn))
        a_tiles = self.axis(rows,mi,self.m,nr)
        b_tiles = self.axis(columns,nj,self.n,nc)
        self.output_columns(columns,a_tiles,b_tiles,kk=kk)
        if self.schedule.tile_group:
            body = self.grouped_output_loops(rows, columns, im, jn, self.m, self.n)
        elif self.schedule.tile_order == 'column-major':
            body = [Instruction('for',attrs=dict(iv=jn,extent=(self.n+bn-1)//bn),body=[
                Instruction('for',attrs=dict(iv=im,extent=(self.m+bm-1)//bm),body=rows+columns)])]
        else:
            body = [Instruction('for',attrs=dict(iv=im,extent=(self.m+bm-1)//bm),body=rows+[
                Instruction('for',attrs=dict(iv=jn,extent=(self.n+bn-1)//bn),body=columns)])]
        return body

    def lower(self):
        body = self.output_body()
        if not self.m or not self.n:
            return self.make_program(body,workspace_bytes=0)
        packing = []
        if self.k:
            from .preparation import PreparationRegion
            # Keep the private layout byte-identical; sharing relocates each operand.
            self.workspace_bytes = (self.size+63)//64*64
            for axis,base,size in ((0,0,self.b_base*8),
                                   (1,self.b_base*8,self.size-self.b_base*8)):
                self.record_workspace(base,size,pinned=True)
                operand = self.dot.args[axis]
                start = len(packing)
                block = self.pack(operand,axis,base//8)
                if axis == 1 and self.schedule.direct_rhs:
                    # Keep fallback storage but do not touch it for contiguous RHS views.
                    stride = self.view_stride(operand,1,packing)
                    contiguous = self.binary(packing,'eq',stride,self.const(packing,1),'bool')
                    other = self.emit(packing,'logical_not','bool',contiguous)
                    packing.append(Instruction('if',args=(other,),body=block))
                else:
                    packing.extend(block)
                layout = dict(kind='vector-view',storage='f64',shape=operand.shape,axis=axis,
                              order='panel-k-lane',lanes=self.lanes,pack_lanes=self.pack_lanes)
                if self.schedule.packed_layout == 'tile-interleaved':
                    layout.update(order='tile-k-panel-lane',panels_per_tile=self.schedule.tile[axis]//self.lanes)
                if axis == 1 and self.schedule.direct_rhs:
                    layout['guard'] = 'column-stride-not-one'
                self.preparations.append(PreparationRegion(operand,base,size,start,len(packing),
                                                           tuple(sorted(layout.items()))))
        return self.make_program(body,setup=packing)


def legacy_program(kernel, schedule, target, *, peeled=False):
    """Reconstruct historical FP64 stages for exact exported-source checks."""
    if schedule.matrix_engine != 'sme' or not any(
            node.op in ('matmul','batched_matmul') and node.args[0].dtype.value == 'f64'
            for node in kernel.nodes):
        return None

    class HistoricalLowerer(FP64SMELowerer):
        if not peeled:
            output_body = FP64SMELowerer.uniform_output_body

        def accumulate(self, body, a_tiles, b_tiles, vectors, *, widths=None):
            super().accumulate(body,a_tiles,b_tiles,vectors)

    return HistoricalLowerer(kernel,schedule,target).lower()
