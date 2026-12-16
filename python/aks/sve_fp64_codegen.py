"""Independent ACLE and LLVM emission for masked FP64 vector operations."""
from .codegen import C_TYPES


VF, VP, VI = '<vscale x 2 x double>', '<vscale x 2 x i1>', '<vscale x 2 x i64>'
MASK, POINTERS = '<vscale x 2 x i32>', '<vscale x 2 x ptr>'


def emit_c(e, ins, depth):
    if ins.op == 'arm_f64_coefficients':
        table, offset = (v.name for v in ins.args)
        ix = f'svindex_u64((uint64_t){offset}, (uint64_t)-1)'
        if ins.attrs['rolling']:
            ix = f'svand_n_u64_x(svptrue_b64(), {ix}, 7)'
        e.lines.append('  '*depth + f'svfloat64_t {ins.result.name} = svreinterpret_f64_u64(svtbl_u64(svreinterpret_u64_f64({table}),{ix}));')
        return
    if ins.op == 'arm_f64_za_clear_row':
        pg, lane = (x.name for x in ins.args)
        tile = ins.attrs['tile']
        e.lines.append('  '*depth + f'svwrite_hor_za64_f64_m({tile}, (uint32_t){lane}, {pg}, svdup_n_f64(0.0));')
        return
    if ins.op in {'arm_f64_range', 'arm_f64_shift', 'arm_f64_za_store_output', 'arm_f64_prefetch'} or (
            ins.op == 'arm_f64_fma' and ins.attrs.get('streaming')):
        from .neighborhood_codegen import emit_c
        return emit_c(e, ins, depth)
    if ins.op == 'arm_f64_za_restore_output':
        from .fp64_za_restore import emit_c
        return emit_c(e, ins, depth)
    if ins.op in ('arm_f64_za_pack_load', 'arm_f64_za_pack_store'):
        from .fp64_streaming_preparation import emit_c
        return emit_c(e, ins, depth)
    if ins.op in ('arm_f64_panel_load', 'arm_f64_panel_store'):
        return emit_panel_c(e, ins, depth)
    op, a, pad = ins.op[8:], [v.name for v in ins.args], '  '*depth
    if op in ('mopa','za_read'):
        tile = ins.attrs['tile']
        if type(tile) is not int or not 0 <= tile < 8:
            raise ValueError('FP64 ZA tile must be an immediate in [0, 7]')
        if op == 'mopa':
            e.lines.append(f'{pad}svmopa_za64_f64_m({tile}, {", ".join(a)});')
            return
        expr = f'svread_hor_za64_f64_m(svdup_n_f64(0), {a[0]}, {tile}, (uint32_t){a[1]})'
    elif op == 'extract':
        expr = f'svlastb_f64({a[0]}, {a[1]})'
    elif op == 'scalar_store':
        e.lines.append(f'{pad}((double *)arg_output_{ins.attrs["output"]})[{a[0]}] = {a[1]};')
        return
    elif op == 'all_true':
        expr = 'svptrue_b64()'
    elif op == 'predicate':
        expr = f'svwhilelt_b64((int64_t)0, {a[0]})'
    elif op == 'splat':
        expr = f'svdup_n_f64({a[0]})'
    elif op == 'pow2i':
        expr = f'svscale_f64_x({a[0]}, svdup_n_f64(1.0), {a[1]})'
    elif op in {'ordered_sum', 'horizontal_sum'}:
        name = 'svadda_f64' if op == 'ordered_sum' else 'svaddv_f64'
        expr = f'{name}({", ".join(a)})'
    elif op == 'from_integer':
        expr = f'svcvt_f64_s64_x({a[0]}, {a[1]})'
    elif op == 'word_zero':
        expr = 'svdup_n_s64(0)'
    elif op == 'word_mla':
        expr = f'svmla_s64_x({", ".join(a)})'
    elif op == 'word_sum_store':
        e.lines.append(f'{pad}{{ uint64_t bits = svaddv_u64({a[0]}, svreinterpret_u64_s64({a[1]})); '
                       f'__builtin_memcpy(arg_output_{ins.attrs["output"]}, &bits, sizeof bits); }}')
        return
    elif op == 'record_load':
        address = f'((const uint8_t *)arg_input_{ins.attrs["input"]} + {a[1]})'
        active = ins.attrs['active_bytes']
        expr = f'svreinterpret_s64_u8(svld1_u8(svwhilelt_b8((int64_t)0, (int64_t){active}), {address}))'
    elif op == 'record_field':
        shift = ins.attrs['byte'] * 8
        bits = f'svreinterpret_u64_s64({a[1]})'
        if shift:
            bits = f'svlsr_n_u64_x({a[0]}, {bits}, {shift})'
        if ins.attrs['signed']:
            expr = f'svasr_n_s64_x({a[0]}, svreinterpret_s64_u64(svlsl_n_u64_x({a[0]}, {bits}, 56)), 56)'
        else:
            expr = f'svreinterpret_s64_u64(svand_n_u64_x({a[0]}, {bits}, 255))'
    elif op == 'integer_load':
        storage = ins.attrs['storage']
        load, scalar = {'i32': ('sw', 'int32_t'), 'i8': ('sb', 'int8_t'),
                        'u8': ('ub', 'uint8_t')}[storage]
        address = f'((const {scalar} *)arg_input_{ins.attrs["input"]} + {a[1]})'
        if ins.attrs.get('paired_words'):
            mask = f'svtrn1_b32({a[0]}, {a[0]})'
            raw = f'svreinterpret_s64_s32(svld1_s32({mask}, {address}))'
            expr = f'svasr_n_s64_x({a[0]}, svlsl_n_s64_x({a[0]}, {raw}, 32), 32)'
        elif ins.attrs['contiguous']:
            expr = f'svld1{load}_s64({a[0]}, {address})'
        else:
            unit = 'index' if storage == 'i32' else 'offset'
            expr = f'svld1{load}_gather_s64{unit}_s64({a[0]}, {address}, svindex_s64(0, {a[2]}))'
    elif op == 'split_predicate':
        expr = f'svunpk{"hi" if ins.attrs["high"] else "lo"}_b({a[0]})'
    elif op == 'widen_half':
        half = '2' if ins.attrs['high'] else '1'
        expr = f'svcvt_f64_f32_x({a[0]}, svzip{half}_f32({a[1]}, {a[1]}))'
    elif op == 'narrow_pair':
        expr = f'svuzp1_f32(svcvt_f32_f64_x(svunpklo_b({a[0]}), {a[1]}), svcvt_f32_f64_x(svunpkhi_b({a[0]}), {a[2]}))'
    elif op == 'select':
        expr = f'svsel_f64({a[1]}, {a[2]}, {a[3]})'
    elif op in {'sqrt', 'abs'}:
        expr = f'sv{op}_f64_x({", ".join(a)})'
    elif op in {'mul', 'add', 'sub', 'div'}:
        expr = f'sv{op}_f64_x({", ".join(a)})'
    elif op == 'fma':
        expr = f'svmla_f64_m({", ".join(a)})'
    elif op in {'load', 'store'}:
        output = op == 'store'
        base = f'arg_output_{ins.attrs["output"]}' if output else f'arg_input_{ins.attrs["input"]}'
        address = f'(({"" if output else "const "}double *){base} + {a[1]})'
        if ins.attrs.get('contiguous'):
            expr = (f'svst1_f64({a[0]}, {address}, {a[3]})' if output
                    else f'svld1_f64({a[0]}, {address})')
        else:
            indices = f'svindex_s64(0, {a[2]})'
            if not output and ins.attrs.get('fa64_direct'):
                # BiSheng 4.2 rejects this ACLE gather even when FA64 is enabled.
                name = ins.result.name
                e.lines += [f'{pad}svfloat64_t {name};',
                    f'{pad}svint64_t {name}_indices = {indices};',
                    f'{pad}__asm__("ld1d %0.d, %1/z, [%2, %3.d, lsl #3]"'
                    f' : "=w"({name}) : "Upl"({a[0]}), "r"({address}), "w"({name}_indices) : "memory");']
                return
            expr = (f'svst1_scatter_s64index_f64({a[0]}, {address}, {indices}, {a[3]})' if output
                    else f'svld1_gather_s64index_f64({a[0]}, {address}, {indices})')
        if output:
            e.lines.append(f'{pad}{expr};')
            return
    else:
        raise NotImplementedError(ins.op)
    e.lines.append(f'{pad}{C_TYPES[ins.result.dtype]} {ins.result.name} = {expr};')


def splat(e, scalar, ty, vector):
    first = e.temp(f'insertelement {vector} poison, {ty} {scalar}, i64 0')
    return f'shufflevector {vector} {first}, {vector} poison, {MASK} zeroinitializer'


def emit_llvm(e, ins):
    if ins.op == 'arm_f64_coefficients':
        table, offset = (e.values[x.name] for x in ins.args)
        lanes=e.temp(e.intrinsic('llvm.experimental.stepvector.nxv2i64',VI,[],[]))
        start=e.temp(splat(e,offset,'i64',VI))
        ix=e.temp(f'sub {VI} {start}, {lanes}')
        if ins.attrs['rolling']:
            mask=e.temp(splat(e,'7','i64',VI))
            ix=e.temp(f'and {VI} {ix}, {mask}')
        bits=e.temp(f'bitcast {VF} {table} to {VI}')
        output=e.temp(e.intrinsic('llvm.aarch64.sve.tbl.nxv2i64',VI,[VI,VI],[bits,ix]))
        e.emit_line(f'%{ins.result.name} = bitcast {VI} {output} to {VF}')
        e.values[ins.result.name]='%'+ins.result.name
        return
    if ins.op == 'arm_f64_za_clear_row':
        pg, lane = (e.values[x.name] for x in ins.args)
        row = e.temp(f'trunc i64 {lane} to i32')
        e.emit_line(e.intrinsic('llvm.aarch64.sme.write.horiz.nxv2f64', 'void',
                    ['i32 immarg', 'i32', VP, VF], [str(ins.attrs['tile']), row, pg, 'zeroinitializer']))
        return
    if ins.op in {'arm_f64_range', 'arm_f64_shift', 'arm_f64_za_store_output', 'arm_f64_prefetch'}:
        from .neighborhood_codegen import emit_llvm
        return emit_llvm(e, ins)
    if ins.op == 'arm_f64_za_restore_output':
        from .fp64_za_restore import emit_llvm
        return emit_llvm(e, ins)
    if ins.op in ('arm_f64_za_pack_load', 'arm_f64_za_pack_store'):
        from .fp64_streaming_preparation import emit_llvm
        return emit_llvm(e, ins)
    if ins.op in ('arm_f64_panel_load', 'arm_f64_panel_store'):
        return emit_panel_llvm(e, ins)
    op, a = ins.op[8:], [e.values[v.name] for v in ins.args]
    if op in ('mopa','za_read'):
        tile = ins.attrs['tile']
        if type(tile) is not int or not 0 <= tile < 8:
            raise ValueError('FP64 ZA tile must be an immediate in [0, 7]')
        if op == 'mopa':
            e.emit_line(e.intrinsic('llvm.aarch64.sme.mopa.nxv2f64', 'void',
                                   ['i32 immarg', VP, VP, VF, VF], [str(tile), *a]))
            return
        row = e.temp(f'trunc i64 {a[1]} to i32')
        expr = e.intrinsic('llvm.aarch64.sme.read.horiz.nxv2f64', VF,
                          [VF, VP, 'i32 immarg', 'i32'], ['zeroinitializer',a[0],str(tile),row])
    elif op == 'extract':
        expr = e.intrinsic('llvm.aarch64.sve.lastb.nxv2f64', 'double', [VP,VF], a)
    elif op == 'scalar_store':
        base = e.pointer('outputs',ins.attrs['output'])
        address = e.temp(f'getelementptr double, ptr {base}, i64 {a[0]}')
        e.emit_line(f'store double {a[1]}, ptr {address}, align 8')
        return
    elif op == 'all_true':
        expr = f'icmp eq {VP} zeroinitializer, zeroinitializer'
    elif op == 'predicate':
        expr = e.intrinsic('llvm.aarch64.sve.whilelt.nxv2i1.i64', VP, ['i64', 'i64'], ['0', a[0]])
    elif op == 'splat':
        expr = splat(e, a[0], 'double', VF)
    elif op == 'pow2i':
        one = e.temp(splat(e, '1.0', 'double', VF))
        expr = e.intrinsic('llvm.aarch64.sve.fscale.nxv2f64', VF, [VP, VF, VI], [a[0], one, a[1]])
    elif op == 'ordered_sum':
        expr = e.intrinsic('llvm.aarch64.sve.fadda.nxv2f64', 'double', [VP, 'double', VF], a)
    elif op == 'horizontal_sum':
        expr = e.intrinsic('llvm.aarch64.sve.faddv.nxv2f64', 'double', [VP, VF], a)
    elif op == 'from_integer':
        expr = e.intrinsic('llvm.aarch64.sve.scvtf.nxv2f64.nxv2i64', VF,
                           [VF, VP, VI], ['zeroinitializer', *a])
    elif op == 'word_zero':
        expr = splat(e, '0', 'i64', VI)
    elif op == 'word_mla':
        product = e.temp(f'mul {VI} {a[2]}, {a[3]}')
        expr = f'add {VI} {a[1]}, {product}'
    elif op == 'word_sum_store':
        base = e.pointer('outputs', ins.attrs['output'])
        total = e.temp(e.intrinsic('llvm.vector.reduce.add.nxv2i64', 'i64', [VI], [a[1]]))
        e.emit_line(f'store i64 {total}, ptr {base}, align 1')
        return
    elif op == 'record_load':
        base = e.pointer('inputs', ins.attrs['input'])
        ptr = e.temp(f'getelementptr i8, ptr {base}, i64 {a[1]}')
        expr = e.intrinsic('llvm.masked.load.nxv2i64.p0', VI,
                           ['ptr', 'i32 immarg', VP, VI], [ptr, '1', a[0], 'zeroinitializer'])
    elif op == 'record_field':
        bits = a[1]
        shift = ins.attrs['byte'] * 8
        if shift:
            amount = e.temp(splat(e, str(shift), 'i64', VI))
            bits = e.temp(f'lshr {VI} {bits}, {amount}')
        byte = e.temp(f'trunc {VI} {bits} to <vscale x 2 x i8>')
        extend = 'sext' if ins.attrs['signed'] else 'zext'
        expr = f'{extend} <vscale x 2 x i8> {byte} to {VI}'
    elif op == 'integer_load':
        storage = ins.attrs['storage']
        ty = 'i32' if storage == 'i32' else 'i8'
        vector = f'<vscale x 2 x {ty}>'
        base = e.pointer('inputs', ins.attrs['input'])
        ptr = e.temp(f'getelementptr {ty}, ptr {base}, i64 {a[1]}')
        if ins.attrs.get('paired_words'):
            words = e.temp(e.intrinsic('llvm.masked.load.nxv2i64.p0', VI,
                           ['ptr', 'i32 immarg', VP, VI], [ptr, '1', a[0], 'zeroinitializer']))
            raw = e.temp(f'trunc {VI} {words} to {vector}')
        elif ins.attrs['contiguous']:
            raw = e.temp(e.intrinsic(f'llvm.masked.load.nxv2{ty}.p0', vector,
                         ['ptr', 'i32 immarg', VP, vector], [ptr, '1', a[0], 'zeroinitializer']))
        else:
            indices = e.temp(e.intrinsic('llvm.aarch64.sve.index.nxv2i64', VI,
                                         ['i64', 'i64'], ['0', a[2]]))
            pointers = e.temp(f'getelementptr {ty}, ptr {ptr}, {VI} {indices}')
            raw = e.temp(e.intrinsic(f'llvm.masked.gather.nxv2{ty}.nxv2p0', vector,
                         [POINTERS, 'i32 immarg', VP, vector], [pointers, '1', a[0], 'zeroinitializer']))
        extend = 'zext' if storage == 'u8' else 'sext'
        expr = f'{extend} {vector} {raw} to {VI}'
    elif op == 'split_predicate':
        p32, pb = '<vscale x 4 x i1>', '<vscale x 16 x i1>'
        unpack = 'hi' if ins.attrs['high'] else 'lo'
        full = e.temp(e.intrinsic('llvm.aarch64.sve.convert.to.svbool.nxv4i1', pb, [p32], a))
        p16 = '<vscale x 8 x i1>'
        split = e.temp(e.intrinsic('llvm.aarch64.sve.punpk' + unpack + '.nxv16i1', p16, [pb], [full]))
        split = e.temp(e.intrinsic('llvm.aarch64.sve.convert.to.svbool.nxv8i1', pb, [p16], [split]))
        expr = e.intrinsic('llvm.aarch64.sve.convert.from.svbool.nxv2i1', VP, [pb], [split])
    elif op == 'widen_half':
        v32 = '<vscale x 4 x float>'
        half = '2' if ins.attrs['high'] else '1'
        duplicated = e.temp(e.intrinsic('llvm.aarch64.sve.zip' + half + '.nxv4f32', v32, [v32, v32], [a[1], a[1]]))
        expr = e.intrinsic('llvm.aarch64.sve.fcvt.f64f32', VF, [VF, VP, v32], ['zeroinitializer', a[0], duplicated])
    elif op == 'narrow_pair':
        v32, p32, pb, p16 = '<vscale x 4 x float>', '<vscale x 4 x i1>', '<vscale x 16 x i1>', '<vscale x 8 x i1>'
        full = e.temp(e.intrinsic('llvm.aarch64.sve.convert.to.svbool.nxv4i1', pb, [p32], [a[0]]))
        halves = []
        for unpack, value in zip(('lo', 'hi'), a[1:]):
            split = e.temp(e.intrinsic('llvm.aarch64.sve.punpk' + unpack + '.nxv16i1', p16, [pb], [full]))
            split = e.temp(e.intrinsic('llvm.aarch64.sve.convert.to.svbool.nxv8i1', pb, [p16], [split]))
            pg = e.temp(e.intrinsic('llvm.aarch64.sve.convert.from.svbool.nxv2i1', VP, [pb], [split]))
            halves.append(e.temp(e.intrinsic('llvm.aarch64.sve.fcvt.f32f64', v32,
                    [v32, VP, VF], ['zeroinitializer', pg, value])))
        expr = e.intrinsic('llvm.aarch64.sve.uzp1.nxv4f32', v32, [v32, v32], halves)
    elif op == 'select':
        expr = f'select {VP} {a[1]}, {VF} {a[2]}, {VF} {a[3]}'
    elif op in {'sqrt', 'abs'}:
        expr = e.intrinsic(f'llvm.aarch64.sve.f{op}.nxv2f64', VF, [VF, VP, VF], ['zeroinitializer', *a])
    elif op in {'mul', 'add', 'sub', 'div'}:
        expr = e.intrinsic(f'llvm.aarch64.sve.f{op}.u.nxv2f64', VF, [VP, VF, VF], a)
    elif op == 'fma':
        expr = e.intrinsic('llvm.aarch64.sve.fmla.nxv2f64', VF, [VP, VF, VF, VF], a)
    elif op in {'load', 'store'}:
        output = op == 'store'
        base = e.pointer('outputs' if output else 'inputs', ins.attrs['output' if output else 'input'])
        address = e.temp(f'getelementptr double, ptr {base}, i64 {a[1]}')
        contiguous = ins.attrs.get('contiguous')
        if not contiguous:
            lanes = e.temp(e.intrinsic('llvm.experimental.stepvector.nxv2i64', VI, [], []))
            stride = e.temp(splat(e, a[2], 'i64', VI))
            offsets = e.temp(f'mul {VI} {lanes}, {stride}')
            address = e.temp(f'getelementptr double, ptr {address}, {VI} {offsets}')
        if output:
            operation = ('llvm.masked.store.nxv2f64.p0' if contiguous else
                         'llvm.masked.scatter.nxv2f64.nxv2p0')
            e.emit_line(e.intrinsic(operation, 'void',
                [VF, 'ptr' if contiguous else POINTERS, 'i32 immarg', VP], [a[3], address, '8', a[0]]))
            return
        operation = ('llvm.masked.load.nxv2f64.p0' if contiguous else
                     'llvm.masked.gather.nxv2f64.nxv2p0')
        expr = e.intrinsic(operation, VF, ['ptr' if contiguous else POINTERS, 'i32 immarg', VP, VF],
                           [address, '8', a[0], 'zeroinitializer'])
    else:
        raise NotImplementedError(ins.op)
    e.emit_line(f'%{ins.result.name} = {expr}')
    e.values[ins.result.name] = '%' + ins.result.name


def panel_vnum(ins):
    value = ins.attrs.get('vnum',0)
    if type(value) is not int or not 0 <= value <= 7 or ('vnum' in ins.attrs and ins.op!='arm_f64_panel_load'):
        raise ValueError('FP64 panel vector offset requires a load and an immediate in [0, 7]')
    return value


def emit_panel_c(emitter, ins, depth):
    predicate, offset, *value = [v.name for v in ins.args]
    pointer = f'((double *)workspace + {offset})'
    vnum = panel_vnum(ins)
    load = f'svld1_vnum_f64({predicate}, {pointer}, {vnum})' if vnum else f'svld1_f64({predicate}, {pointer})'
    text = (f'svfloat64_t {ins.result.name} = {load};'
            if not value else f'svst1_f64({predicate}, {pointer}, {value[0]});')
    emitter.lines.append('  '*depth + text)


def emit_panel_llvm(emitter, ins):
    predicate, offset, *value = [emitter.values[v.name] for v in ins.args]
    address = emitter.temp(f'getelementptr double, ptr %workspace, i64 {offset}')
    vnum = panel_vnum(ins)
    if vnum:
        address = emitter.temp(f'getelementptr {VF}, ptr {address}, i64 {vnum}')
    if value:
        emitter.emit_line(emitter.intrinsic('llvm.masked.store.nxv2f64.p0', 'void',
            [VF, 'ptr', 'i32 immarg', VP], [value[0], address, '8', predicate]))
    else:
        expr = emitter.intrinsic('llvm.masked.load.nxv2f64.p0', VF,
            ['ptr', 'i32 immarg', VP, VF], [address, '8', predicate, 'zeroinitializer'])
        emitter.emit_line(f'%{ins.result.name} = {expr}')
        emitter.values[ins.result.name] = '%' + ins.result.name
