"""Emission for FP64 affine-neighborhood operations."""
from . import sve_fp64_codegen as emission


def emit_c(e, ins, depth):
    a=[v.name for v in ins.args]
    pad='  '*depth
    if ins.op=='arm_f64_prefetch':
        write = 'output' in ins.attrs
        kind = 'output' if write else 'input'
        e.lines.append(f'{pad}__builtin_prefetch((const double*)arg_{kind}_{ins.attrs[kind]}+{a[0]}, {int(write)}, 3);')
    elif ins.op=='arm_f64_shift':
        e.lines.append(f'{pad}svfloat64_t {ins.result.name} = svext_f64({a[0]}, {a[1]}, {ins.attrs["shift"]});')
    elif ins.op=='arm_f64_fma':
        # BiSheng rejects the vector ACLE overload in streaming functions.
        name=ins.result.name
        e.lines += [f'{pad}svfloat64_t {name} = {a[1]};',
            f'{pad}__asm__("fmla %0.d, %1/m, %2.d, %3.d" : "+w"({name}) : "Upl"({a[0]}), "w"({a[2]}), "w"({a[3]}));']
    elif ins.op=='arm_f64_range':
        expression=f'svand_b_z(svptrue_b64(), svcmpge_n_s64(svptrue_b64(), svindex_s64(0,1), {a[0]}), svcmplt_n_s64(svptrue_b64(), svindex_s64(0,1), {a[1]}))'
        e.lines.append(f'{pad}svbool_t {ins.result.name} = {expression};')
    elif ins.op=='arm_f64_za_store_output':
        e.lines.append(f'{pad}svst1_hor_za64({ins.attrs["tile"]}, (uint32_t){a[1]}, {a[0]}, (double*)arg_output_0+{a[2]});')
    else:
        raise NotImplementedError(ins.op)


def emit_llvm(e, ins):
    a=[e.values[v.name] for v in ins.args]
    if ins.op=='arm_f64_prefetch':
        write = 'output' in ins.attrs
        base = e.pointer('outputs', ins.attrs['output']) if write else e.pointer('inputs', ins.attrs['input'])
        address=e.temp(f'getelementptr double, ptr {base}, i64 {a[0]}')
        e.emit_line(e.intrinsic('llvm.prefetch.p0','void',
            ['ptr','i32 immarg','i32 immarg','i32 immarg'],[address,str(int(write)),'3','1']))
    elif ins.op=='arm_f64_shift':
        expr=e.intrinsic('llvm.aarch64.sve.ext.nxv2f64',emission.VF,
                        [emission.VF,emission.VF,'i32 immarg'],[*a,str(ins.attrs['shift'])])
        e.emit_line(f'%{ins.result.name} = {expr}')
        e.values[ins.result.name]='%'+ins.result.name
    elif ins.op=='arm_f64_range' and ins.attrs.get('prefix_mask'):
        intrinsic = 'llvm.aarch64.sve.whilelt.nxv2i1.i64'
        before = e.temp(e.intrinsic(intrinsic,emission.VP,['i64','i64'],['0',a[0]]))
        below = e.temp(e.intrinsic(intrinsic,emission.VP,['i64','i64'],['0',a[1]]))
        ones = (f'shufflevector ({emission.VP} insertelement ({emission.VP} poison, i1 true, i64 0), '
                f'{emission.VP} poison, <vscale x 2 x i32> zeroinitializer)')
        inside = e.temp(f'xor {emission.VP} {before}, {ones}')
        e.emit_line(f'%{ins.result.name} = and {emission.VP} {below}, {inside}')
        e.values[ins.result.name]='%'+ins.result.name
    elif ins.op=='arm_f64_range':
        lanes=e.temp(e.intrinsic('llvm.experimental.stepvector.nxv2i64',emission.VI,[],[]))
        start=e.temp(emission.splat(e,a[0],'i64',emission.VI))
        end=e.temp(emission.splat(e,a[1],'i64',emission.VI))
        low=e.temp(f'icmp sge {emission.VI} {lanes}, {start}')
        high=e.temp(f'icmp slt {emission.VI} {lanes}, {end}')
        e.emit_line(f'%{ins.result.name} = and {emission.VP} {low}, {high}')
        e.values[ins.result.name]='%'+ins.result.name
    elif ins.op=='arm_f64_za_store_output':
        row=e.temp(f'trunc i64 {a[1]} to i32')
        base=e.pointer('outputs',0)
        address=e.temp(f'getelementptr double, ptr {base}, i64 {a[2]}')
        e.emit_line(e.intrinsic('llvm.aarch64.sme.st1d.horiz','void',
            [emission.VP,'ptr','i32 immarg','i32'],[a[0],address,str(ins.attrs['tile']),row]))
    else:
        raise NotImplementedError(ins.op)
