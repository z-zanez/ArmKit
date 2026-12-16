"""Ordinary typed reference loads/stores, with guards before pointer formation."""

from dataclasses import replace

from .atomic_memory import (ATOMIC_ALIGNMENT_STATUS, ATOMIC_BOUNDS_STATUS,
                            ATOMIC_LAYOUT_STATUS, buffer_ref)
from .atomic_codegen import _check
from .reference_memory import DTYPES, VECTOR_OPS


def _checked_half_gather(ins, access):
    # Called after active-lane bounds checks, or their static proof. Byte
    # displacements fit signed INT32; inactive indices are zeroed by gather.
    if access.dtype in {'f16', 'bf16'} and 0 < access.count <= 2**30:
        return replace(ins, attrs={**ins.attrs, 'byte_offsets_i32': True})
    return ins


def emit_c(emitter, ins, depth):
    if ins.op in VECTOR_OPS:
        return emit_vector_c(emitter, ins, depth)
    from .codegen import C_TYPES
    pad, ref = '  ' * depth, buffer_ref(ins)
    access = emitter.reference_buffers[ref]
    dtype, width = access.dtype, DTYPES[access.dtype]
    storage = 'uint8_t' if dtype == 'bool' else C_TYPES[dtype]
    index = ins.args[0].name
    base = f'arg_{ref.kind}_{ref.slot}'
    emitter.lines += [
        f'{pad}if ({index} < 0 || {index} >= {access.count}) return {ATOMIC_BOUNDS_STATUS};',
        f'{pad}if (!{base} || ((uintptr_t){base} & {width - 1})) return {ATOMIC_ALIGNMENT_STATUS};',
    ]
    for stride, expected in access.strides:
        emitter.lines.append(f'{pad}if (arg_stride_{stride} != {expected}) return {ATOMIC_LAYOUT_STATUS};')
    if ins.op == 'reference_write':
        emitter.lines.append(f'{pad}(({storage} *){base})[{index}] = {ins.args[1].name};')
    else:
        expression = f'((const {storage} *){base})[{index}]'
        if dtype == 'bool': expression += ' != 0'
        emitter.lines.append(f'{pad}{C_TYPES[dtype]} {ins.result.name} = {expression};')


def emit_llvm(emitter, ins):
    if ins.op in VECTOR_OPS:
        return emit_vector_llvm(emitter, ins)
    from .codegen import LLVM_TYPES
    ref = buffer_ref(ins)
    access = emitter.reference_buffers[ref]
    dtype, width = access.dtype, DTYPES[access.dtype]
    ty = LLVM_TYPES[dtype]
    storage = 'i8' if dtype == 'bool' else ty
    args = [emitter.values[value.name] for value in ins.args]
    _check(emitter, emitter.temp(f'icmp ult i64 {args[0]}, {access.count}'), ATOMIC_BOUNDS_STATUS)
    base = emitter.pointer(ref.kind + 's', ref.slot)
    address = emitter.temp(f'ptrtoint ptr {base} to i64')
    aligned = emitter.temp(f'and i64 {address}, {width - 1}')
    aligned = emitter.temp(f'icmp eq i64 {aligned}, 0')
    nonnull = emitter.temp(f'icmp ne ptr {base}, null')
    _check(emitter, emitter.temp(f'and i1 {aligned}, {nonnull}'), ATOMIC_ALIGNMENT_STATUS)
    for stride, expected in access.strides:
        _check(emitter, emitter.temp(f'icmp eq i64 {emitter.stride_values[stride]}, {expected}'),
               ATOMIC_LAYOUT_STATUS)
    pointer = emitter.temp(f'getelementptr {storage}, ptr {base}, i64 {args[0]}')
    if ins.op == 'reference_write':
        value = emitter.temp(f'zext i1 {args[1]} to i8') if dtype == 'bool' else args[1]
        emitter.emit_line(f'store {storage} {value}, ptr {pointer}, align {width}')
    else:
        result = emitter.temp(f'load {storage}, ptr {pointer}, align {width}')
        if dtype == 'bool': result = emitter.temp(f'icmp ne i8 {result}, 0')
        name = ins.result.name
        emitter.emit_line(f'%{name} = select i1 true, {ty} {result}, {ty} {result}')
        emitter.values[name] = '%' + name


def emit_vector_c(emitter, ins, depth):
    from .codegen import C_TYPES
    pad, ref = '  ' * depth, buffer_ref(ins)
    access = emitter.reference_buffers[ref]
    pg, index, fallback = (arg.name for arg in ins.args[:3])
    width = DTYPES[access.dtype]
    base = f'arg_input_{ref.slot}'
    limit = access.count - int('byte_halfword' in ins.attrs)
    if not ins.attrs.get('in_bounds'):
        invalid = f'svcmpge_n_u32({pg}, svreinterpret_u32_s32({index}), {limit}U)'
        emitter.lines.append(f'{pad}if (svptest_any({pg}, {invalid})) return {ATOMIC_BOUNDS_STATUS};')
    emitter.lines.append(f'{pad}if (!{base} || ((uintptr_t){base} & {width - 1})) return {ATOMIC_ALIGNMENT_STATUS};')
    for stride, expected in access.strides:
        emitter.lines.append(f'{pad}if (arg_stride_{stride} != {expected}) return {ATOMIC_LAYOUT_STATUS};')
    if ins.op == 'reference_vector_write':
        if ins.attrs.get('paired_half'):
            origin, second_pg, second = (arg.name for arg in ins.args[3:])
            predicate = f'svuzp1_b16({pg}, {second_pg})'
            value = f'svuzp1_u16(svreinterpret_u16_s32({fallback}), svreinterpret_u16_s32({second}))'
            emitter.lines.append(f'{pad}svst1_u16({predicate}, (uint16_t *){base} + {origin}, {value});')
            return
        if ins.attrs.get('unique'):
            value = fallback
            operation, ty = {'f32': ('svst1_scatter_s32index_f32', 'float'),
                             'i32': ('svst1_scatter_s32index_s32', 'int32_t'),
                             'i8': ('svst1b_scatter_s32offset_s32', 'int8_t'),
                             'u8': ('svst1b_scatter_s32offset_s32', 'int8_t'),
                             'f16': ('svst1h_scatter_s32index_s32', 'int16_t'),
                             'bf16': ('svst1h_scatter_s32index_s32', 'int16_t'),
                             'bool': ('svst1b_scatter_s32offset_u32', 'uint8_t')}[access.dtype]
            if access.dtype == 'bool':
                value = f'svsel_u32({value}, svdup_n_u32(1), svdup_n_u32(0))'
            emitter.lines.append(f'{pad}{operation}({pg}, ({ty} *){base}, {index}, {value});')
            return
        origin, value = ins.args[3].name, fallback
        if not ins.attrs.get('origin_in_bounds'):
            emitter.lines.append(f'{pad}if ({origin} < 0 || {origin} >= {access.count}) return {ATOMIC_BOUNDS_STATUS};')
        storage = access.dtype
        operation, ty = {'f32': ('svst1_f32', 'float'), 'i32': ('svst1_s32', 'int32_t'),
                         'i8': ('svst1b_s32', 'int8_t'), 'u8': ('svst1b_s32', 'int8_t'),
                         'f16': ('svst1h_s32', 'int16_t'), 'bf16': ('svst1h_s32', 'int16_t'),
                         'bool': ('svst1b_u32', 'uint8_t')}[storage]
        if storage == 'bool':
            value = f'svsel_u32({value}, svdup_n_u32(1), svdup_n_u32(0))'
        emitter.lines.append(f'{pad}{operation}({pg}, ({ty} *){base} + {origin}, {value});')
        return
    if 'byte_halfword' in ins.attrs:
        # Only active lanes address storage. Lane zero itself can be masked.
        signed = ins.attrs['byte_halfword'] == 'signed'
        scalar, op = ('int16_t', 'svld1sh_s32') if signed else ('uint16_t', 'svld1uh_s32')
        origin = ins.args[3].name
        pointer = f'(const {scalar} *)((uintptr_t){base} + (uintptr_t){origin})'
        emitter.lines.append(f'{pad}svint32_t {ins.result.name} = svsel_s32('
                             f'{pg}, {op}({pg}, {pointer}), {fallback});')
        return
    if ins.attrs.get('packed_pair') or ins.attrs.get('packed_word'):
        terms = 4 // width
        if not ins.attrs.get('in_bounds'):
            emitter.lines.append(f'{pad}if (svptest_any({pg}, svcmpge_n_s32({pg}, {index}, {access.count-terms+1}))) return {ATOMIC_BOUNDS_STATUS};')
        if ins.attrs.get('contiguous'):
            origin = ins.args[3].name
            value = f'svld1_s32({pg}, (const int32_t *)((const uint{width*8}_t *){base} + {origin}))'
        else:
            safe = f'svsel_s32({pg}, {index}, svdup_n_s32(0))'
            streaming = getattr(emitter, 'fa64_stream', False)
            bounded = streaming and access.count > 0
            load = 'aks_fa64_words' if streaming else 'svld1_gather_s32offset_s32'
            if bounded:
                load += '_read'
            extra = f', {access.count * width}ULL' if bounded else ''
            offsets = safe if width == 1 else f'svlsl_n_s32_x({pg}, {safe}, 1)'
            value = f'{load}({pg}, (const int32_t *){base}, {offsets}{extra})'
        emitter.lines.append(f'{pad}svint32_t {ins.result.name} = svsel_s32({pg}, {value}, {fallback});')
        return
    ins = _checked_half_gather(ins, access)
    if getattr(emitter, 'fa64_stream', False) and access.count > 0:
        ins = replace(ins, attrs={**ins.attrs, 'fa64_read_bytes': access.count * width})
    if ins.attrs.get('reverse'):
        origin = ins.args[3].name
        ty,suffix = ('float','f32') if access.dtype=='f32' else ('int32_t','s32')
        result = ins.result.name
        if ins.attrs.get('reverse_window'):
            emitter.lines.append(f'{pad}{C_TYPES[ins.result.dtype]} {result} = svsel_{suffix}('
                f'{pg}, svrev_{suffix}(svld1_{suffix}(svrev_b32({pg}), '
                f'(const {ty} *){base} + ({origin} - ((int64_t)svcntw()-1)))), {fallback});')
            return

        emitter.lines += [f'{pad}{C_TYPES[ins.result.dtype]} {result};',
            f'{pad}if ({origin} >= (int64_t)svcntw()-1 && {origin} < {access.count}) {{',
            f'{pad}  svbool_t reverse_pg = svrev_b32({pg});',
            f'{pad}  {C_TYPES[ins.result.dtype]} reverse_value = svld1_{suffix}(reverse_pg, '
            f'(const {ty} *){base} + ({origin} - ((int64_t)svcntw()-1)));',
            f'{pad}  {result} = svsel_{suffix}({pg}, svrev_{suffix}(reverse_value), {fallback});',
            f'{pad}}} else {{']
        expression = emitter.gather(ins,[pg,index,fallback,'1'],depth+1)
        emitter.lines += [f'{pad}  {result} = {expression};',f'{pad}}}']
        return
    if ins.attrs.get('origin_in_bounds'):
        direct = replace(ins, attrs={'input': ref.slot, 'storage': access.dtype,
                                     'affine_view': True, 'unit_stride': True})
        expression = emitter.gather(direct, [pg, index, fallback, '1', ins.args[3].name], depth)
        emitter.lines.append(f'{pad}{C_TYPES[ins.result.dtype]} {ins.result.name} = {expression};')
        return
    if ins.attrs.get('contiguous'):
        origin = ins.args[3].name
        emitter.lines += [f'{pad}{C_TYPES[ins.result.dtype]} {ins.result.name};',
            f'{pad}if ({origin} >= 0 && {origin} < {access.count}) {{']
        direct = replace(ins, attrs={'input': ref.slot, 'storage': access.dtype,
                                     'affine_view': True, 'unit_stride': True})
        expression = emitter.gather(direct, [pg, index, fallback, '1', origin], depth + 1)
        emitter.lines += [f'{pad}  {ins.result.name} = {expression};', f'{pad}}} else {{']
        expression = emitter.gather(ins, [pg, index, fallback, '1'], depth + 1)
        emitter.lines += [f'{pad}  {ins.result.name} = {expression};', f'{pad}}}']
    else:
        expression = emitter.gather(ins, [pg, index, fallback, '1'], depth)
        emitter.lines.append(f'{pad}{C_TYPES[ins.result.dtype]} {ins.result.name} = {expression};')


def emit_vector_llvm(emitter, ins):
    ref = buffer_ref(ins)
    access = emitter.reference_buffers[ref]
    pg, index, fallback = (emitter.values[arg.name] for arg in ins.args[:3])
    limit = access.count - int('byte_halfword' in ins.attrs)
    if not ins.attrs.get('in_bounds'):
        invalid = emitter.temp(f'icmp uge {emitter.vi} {index}, {emitter.vector_integer_constant(limit)}')
        invalid = emitter.temp(f'and {emitter.vp} {pg}, {invalid}')
        any_invalid = emitter.temp(emitter.intrinsic('llvm.vector.reduce.or.nxv4i1', 'i1',
                                                    [emitter.vp], [invalid]))
        _check(emitter, emitter.temp(f'xor i1 {any_invalid}, true'), ATOMIC_BOUNDS_STATUS)
    base = emitter.pointer('inputs', ref.slot)
    address = emitter.temp(f'ptrtoint ptr {base} to i64')
    aligned = emitter.temp(f'and i64 {address}, {DTYPES[access.dtype] - 1}')
    aligned = emitter.temp(f'icmp eq i64 {aligned}, 0')
    nonnull = emitter.temp(f'icmp ne ptr {base}, null')
    _check(emitter, emitter.temp(f'and i1 {aligned}, {nonnull}'), ATOMIC_ALIGNMENT_STATUS)
    for stride, expected in access.strides:
        _check(emitter, emitter.temp(f'icmp eq i64 {emitter.stride_values[stride]}, {expected}'), ATOMIC_LAYOUT_STATUS)
    if ins.op == 'reference_vector_write':
        if ins.attrs.get('paired_half'):
            origin, second_pg, second = (emitter.values[arg.name] for arg in ins.args[3:])
            vector, predicate = '<vscale x 8 x i16>', '<vscale x 8 x i1>'
            halves, masks = [], []
            for bits, mask in ((fallback, pg), (second, second_pg)):
                halves.append(emitter.temp(f'bitcast {emitter.vi} {bits} to {vector}'))
                wide = emitter.temp(emitter.intrinsic('llvm.aarch64.sve.convert.to.svbool.nxv4i1',
                    emitter.pb, [emitter.vp], [mask]))
                masks.append(emitter.temp(emitter.intrinsic('llvm.aarch64.sve.convert.from.svbool.nxv8i1',
                    predicate, [emitter.pb], [wide])))
            packed = emitter.temp(emitter.intrinsic('llvm.aarch64.sve.uzp1.nxv8i16',
                vector, [vector, vector], halves))
            mask = emitter.temp(emitter.intrinsic('llvm.aarch64.sve.uzp1.nxv8i1',
                predicate, [predicate, predicate], masks))
            pointer = emitter.temp(f'getelementptr i16, ptr {base}, i64 {origin}')
            emitter.emit_line(emitter.intrinsic('llvm.masked.store.nxv8i16.p0', 'void',
                [vector, 'ptr', 'i32 immarg', predicate], [packed, pointer, '2', mask]))
            return
        value = fallback
        scalar, vector, suffix = ('float', emitter.vf, 'f32') if access.dtype == 'f32' else ('i32', emitter.vi, 'i32')
        if access.dtype in {'i8', 'u8', 'bool'}:
            scalar, vector, suffix = 'i8', emitter.vnarrow, 'i8'
            value = (emitter.temp(f'zext {emitter.vp} {value} to {vector}') if access.dtype == 'bool'
                     else emitter.temp(f'trunc {emitter.vi} {value} to {vector}'))
        elif access.dtype in {'f16', 'bf16'}:
            scalar, vector, suffix = 'i16', '<vscale x 4 x i16>', 'i16'
            value = emitter.temp(f'trunc {emitter.vi} {value} to {vector}')
        if ins.attrs.get('unique'):
            # Inactive indices never form an out-of-root address.
            safe_index = emitter.temp(f'select {emitter.vp} {pg}, {emitter.vi} {index}, {emitter.vi} zeroinitializer')
            address = emitter.temp(f'getelementptr {scalar}, ptr {base}, {emitter.vi} {safe_index}')
            emitter.emit_line(emitter.intrinsic(f'llvm.masked.scatter.nxv4{suffix}.nxv4p0', 'void',
                [vector, '<vscale x 4 x ptr>', 'i32 immarg', emitter.vp], [value, address, str(DTYPES[access.dtype]), pg]))
        else:
            origin = emitter.values[ins.args[3].name]
            if not ins.attrs.get('origin_in_bounds'):
                _check(emitter, emitter.temp(f'icmp ult i64 {origin}, {access.count}'), ATOMIC_BOUNDS_STATUS)
            address = emitter.temp(f'getelementptr {scalar}, ptr {base}, i64 {origin}')
            emitter.emit_line(emitter.intrinsic(f'llvm.masked.store.nxv4{suffix}.p0', 'void',
                [vector, 'ptr', 'i32 immarg', emitter.vp], [value, address, str(DTYPES[access.dtype]), pg]))
        return
    if 'byte_halfword' in ins.attrs:
        origin = emitter.values[ins.args[3].name]
        address = emitter.temp(f'getelementptr i8, ptr {base}, i64 {origin}')
        raw = '<vscale x 4 x i16>'
        halves = emitter.temp(emitter.intrinsic('llvm.masked.load.nxv4i16.p0', raw,
            ['ptr', 'i32 immarg', emitter.vp, raw], [address, '1', pg, 'zeroinitializer']))
        op = 'sext' if ins.attrs['byte_halfword'] == 'signed' else 'zext'
        loaded = emitter.temp(f'{op} {raw} {halves} to {emitter.vi}')
        emitter.values[ins.result.name] = emitter.temp(
            f'select {emitter.vp} {pg}, {emitter.vi} {loaded}, {emitter.vi} {fallback}')
        return
    if ins.attrs.get('packed_pair') or ins.attrs.get('packed_word'):
        width = DTYPES[access.dtype]
        if not ins.attrs.get('in_bounds'):
            invalid = emitter.temp(f'icmp uge {emitter.vi} {index}, {emitter.vector_integer_constant(access.count-4//width+1)}')
            invalid = emitter.temp(f'and {emitter.vp} {pg}, {invalid}')
            any_invalid = emitter.temp(emitter.intrinsic('llvm.vector.reduce.or.nxv4i1', 'i1', [emitter.vp], [invalid]))
            _check(emitter, emitter.temp(f'xor i1 {any_invalid}, true'), ATOMIC_BOUNDS_STATUS)
        if ins.attrs.get('contiguous'):
            origin = emitter.values[ins.args[3].name]
            address = emitter.temp(f'getelementptr i{width*8}, ptr {base}, i64 {origin}')
            loaded = emitter.temp(emitter.intrinsic('llvm.masked.load.nxv4i32.p0', emitter.vi,
                ['ptr', 'i32 immarg', emitter.vp, emitter.vi], [address, str(width), pg, fallback]))
        else:
            safe = emitter.temp(f'select {emitter.vp} {pg}, {emitter.vi} {index}, {emitter.vi} zeroinitializer')
            offsets = safe if width == 1 else emitter.temp(f'shl {emitter.vi} {safe}, {emitter.vector_integer_constant(1)}')
            loaded = emitter.temp(emitter.intrinsic('llvm.aarch64.sve.ld1.gather.sxtw.nxv4i32', emitter.vi,
                [emitter.vp, 'ptr', emitter.vi], [pg, base, offsets]))
        name = ins.result.name
        emitter.emit_line(f'%{name} = select {emitter.vp} {pg}, {emitter.vi} {loaded}, {emitter.vi} {fallback}')
        emitter.values[name] = '%' + name
        return
    ins = _checked_half_gather(ins, access)
    if ins.attrs.get('reverse'):
        _reverse_llvm(emitter,ins,access,base,pg,index,fallback)
        return
    if ins.attrs.get('origin_in_bounds'):
        direct = replace(ins, attrs={'input': ref.slot, 'storage': access.dtype,
                                     'affine_view': True, 'unit_stride': True})
        origin = emitter.values[ins.args[3].name]
        expression = emitter.gather(direct, [pg, index, fallback, '1', origin])
    elif ins.attrs.get('contiguous'):
        from .codegen import LLVM_TYPES
        origin = emitter.values[ins.args[3].name]
        safe_origin = emitter.temp(f'icmp ult i64 {origin}, {access.count}')
        direct_label, gather_label, end = [emitter.name() for _ in range(3)]
        emitter.emit_line(f'br i1 {safe_origin}, label %{direct_label}, label %{gather_label}')
        emitter.label(direct_label)
        direct = replace(ins, attrs={'input': ref.slot, 'storage': access.dtype,
                                     'affine_view': True, 'unit_stride': True})
        loaded = emitter.temp(emitter.gather(direct, [pg, index, fallback, '1', origin]))
        first_block = emitter.current
        emitter.emit_line(f'br label %{end}')
        emitter.label(gather_label)
        gathered = emitter.temp(emitter.gather(ins, [pg, index, fallback, '1']))
        second_block = emitter.current
        emitter.emit_line(f'br label %{end}')
        emitter.label(end)
        expression = f'phi {LLVM_TYPES[ins.result.dtype]} [{loaded}, %{first_block}], [{gathered}, %{second_block}]'
    else:
        expression = emitter.gather(ins, [pg, index, fallback, '1'])
    name = ins.result.name
    emitter.emit_line(f'%{name} = {expression}')
    emitter.values[name] = '%' + name

def _reverse_llvm(e,ins,access,base,pg,index,fallback):
    origin=e.values[ins.args[3].name]
    vector,scalar,suffix=(e.vf,'float','f32') if access.dtype=='f32' else (e.vi,'i32','i32')
    scale=e.temp(e.intrinsic('llvm.vscale.i64','i64',[],[]))
    lanes=e.temp(f'mul i64 {scale}, 4')
    last=e.temp(f'sub i64 {lanes}, 1')
    if ins.attrs.get('reverse_window'):
        start=e.temp(f'sub i64 {origin}, {last}')
        pointer=e.temp(f'getelementptr {scalar}, ptr {base}, i64 {start}')
        reverse_pg=e.temp(e.intrinsic('llvm.experimental.vector.reverse.nxv4i1',e.vp,[e.vp],[pg]))
        loaded=e.temp(e.intrinsic(f'llvm.masked.load.nxv4{suffix}.p0',vector,
            ['ptr','i32 immarg',e.vp,vector],[pointer,'4',reverse_pg,'zeroinitializer']))
        reversed_value=e.temp(e.intrinsic(f'llvm.experimental.vector.reverse.nxv4{suffix}',vector,[vector],[loaded]))
        name=ins.result.name
        e.emit_line(f'%{name} = select {e.vp} {pg}, {vector} {reversed_value}, {vector} {fallback}')
        e.values[name]='%'+name
        return

    low=e.temp(f'icmp sge i64 {origin}, {last}')
    high=e.temp(f'icmp slt i64 {origin}, {access.count}')
    valid=e.temp(f'and i1 {low}, {high}')
    direct,gather,end=[e.name() for _ in range(3)]
    e.emit_line(f'br i1 {valid}, label %{direct}, label %{gather}')
    e.label(direct)
    start=e.temp(f'sub i64 {origin}, {last}')
    pointer=e.temp(f'getelementptr {scalar}, ptr {base}, i64 {start}')
    reverse_pg=e.temp(e.intrinsic('llvm.experimental.vector.reverse.nxv4i1',e.vp,[e.vp],[pg]))
    loaded=e.temp(e.intrinsic(f'llvm.masked.load.nxv4{suffix}.p0',vector,
        ['ptr','i32 immarg',e.vp,vector],[pointer,'4',reverse_pg,'zeroinitializer']))
    reversed_value=e.temp(e.intrinsic(f'llvm.experimental.vector.reverse.nxv4{suffix}',vector,[vector],[loaded]))
    value=e.temp(f'select {e.vp} {pg}, {vector} {reversed_value}, {vector} {fallback}')
    first=e.current
    e.emit_line(f'br label %{end}')
    e.label(gather)
    gathered=e.temp(e.gather(ins,[pg,index,fallback,'1']))
    second=e.current
    e.emit_line(f'br label %{end}')
    e.label(end)
    name=ins.result.name
    e.emit_line(f'%{name} = phi {vector} [{value}, %{first}], [{gathered}, %{second}]')
    e.values[name]='%'+name
