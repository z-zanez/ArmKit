"""Restore ordered partial sums directly from contiguous output into ZA."""


def emit_c(e, ins, depth):
    pg, row, offset, stride = [v.name for v in ins.args]
    tile, pad = ins.attrs['tile'], '  '*depth
    if type(tile) is not int or not 0 <= tile < 8:
        raise ValueError('FP64 ZA tile must be an immediate in [0, 7]')
    address = f"(const double *)arg_output_{ins.attrs['output']} + {offset}"
    if ins.attrs['contiguous']:
        e.lines.append(f'{pad}svld1_hor_za64({tile}, (uint32_t){row}, {pg}, {address});')
    else:
        name = f'aks_restore_{tile}_{row}'
        e.lines += [f'{pad}svfloat64_t {name};',
                    f'{pad}svint64_t {name}_indices = svindex_s64(0, {stride});',
                    f'{pad}__asm__("ld1d %0.d, %1/z, [%2, %3.d, lsl #3]"'
                    f' : "=w"({name}) : "Upl"({pg}), "r"({address}), "w"({name}_indices) : "memory");',
                    f'{pad}svwrite_hor_za64_f64_m({tile}, (uint32_t){row}, {pg}, {name});']


def emit_llvm(e, ins):
    from . import sve_fp64_codegen as fp64
    pg, row, offset, stride = [e.values[v.name] for v in ins.args]
    tile = ins.attrs['tile']
    if type(tile) is not int or not 0 <= tile < 8:
        raise ValueError('FP64 ZA tile must be an immediate in [0, 7]')
    row = e.temp(f'trunc i64 {row} to i32')
    base = e.pointer('outputs', ins.attrs['output'])
    address = e.temp(f'getelementptr double, ptr {base}, i64 {offset}')
    vp, vf, vi = fp64.VP, fp64.VF, fp64.VI
    if ins.attrs['contiguous']:
        e.emit_line(e.intrinsic('llvm.aarch64.sme.ld1d.horiz', 'void',
            [vp, 'ptr', 'i32 immarg', 'i32'], [pg, address, str(tile), row]))
    else:
        lanes = e.temp(e.intrinsic('llvm.experimental.stepvector.nxv2i64', vi, [], []))
        step = e.temp(fp64.splat(e, stride, 'i64', vi))
        offsets = e.temp(f'mul {vi} {lanes}, {step}')
        pointers = e.temp(f'getelementptr double, ptr {address}, {vi} {offsets}')
        value = e.temp(e.intrinsic('llvm.masked.gather.nxv2f64.nxv2p0', vf,
            [fp64.POINTERS, 'i32 immarg', vp, vf], [pointers, '8', pg, 'zeroinitializer']))
        e.emit_line(e.intrinsic('llvm.aarch64.sme.write.horiz.nxv2f64', 'void',
            ['i32 immarg', 'i32', vp, vf], [str(tile), row, pg, value]))
