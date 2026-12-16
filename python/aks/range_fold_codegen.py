"""Descriptor guards and scalar loads dominated by range-fold bounds proofs."""
from .atomic_memory import BufferRef
from .reference_memory import DTYPES


def emit_c(e, ins, depth):
    if ins.op not in {'fold_load', 'fold_layout'}:
        return vector_c(e, ins, depth)
    from .codegen import C_TYPES
    slot = ins.attrs['slot']
    access = e.reference_buffers[BufferRef('input', slot)]
    ptr = f'arg_input_{slot}'
    if ins.op == 'fold_layout':
        terms = [ptr, f'!((uintptr_t){ptr} & {DTYPES[access.dtype]-1})']
        terms.extend(f'arg_stride_{i} == {step}' for i, step in access.strides)
        rhs = ' && '.join(terms)
    else:
        rhs = f'((const {C_TYPES[access.dtype]} *){ptr})[{ins.args[0].name}]'
    e.lines.append('  '*depth + f'{C_TYPES[ins.result.dtype]} {ins.result.name} = {rhs};')


def emit_llvm(e, ins):
    if ins.op not in {'fold_load', 'fold_layout'}:
        return vector_llvm(e, ins)
    from .codegen import LLVM_TYPES
    slot = ins.attrs['slot']
    access = e.reference_buffers[BufferRef('input', slot)]
    ptr = e.pointer('inputs', slot)
    if ins.op == 'fold_layout':
        addr = e.temp(f'ptrtoint ptr {ptr} to i64')
        low = e.temp(f'and i64 {addr}, {DTYPES[access.dtype]-1}')
        valid = e.temp(f'icmp eq i64 {low}, 0')
        present = e.temp(f'icmp ne ptr {ptr}, null')
        result = e.temp(f'and i1 {valid}, {present}')
        for i, step in access.strides:
            match = e.temp(f'icmp eq i64 {e.stride_values[i]}, {step}')
            result = e.temp(f'and i1 {result}, {match}')
    else:
        ty = LLVM_TYPES[access.dtype]
        addr = e.temp(f'getelementptr {ty}, ptr {ptr}, i64 {e.values[ins.args[0].name]}')
        result = e.temp(f'load {ty}, ptr {addr}, align {DTYPES[access.dtype]}')
    e.values[ins.result.name] = result


def vector_c(e, ins, depth):
    from .atomic_memory import ATOMIC_BOUNDS_STATUS
    from .codegen import C_TYPES
    pad = '  '*depth
    args = [v.name for v in ins.args]
    pg = args[0]
    dtype = ins.result.dtype
    if ins.op == 'fold_ordered_sum':
        rhs = f'svadda_{dtype}({", ".join(args)})'
    else:
        slot = ins.attrs['slot']
        access = e.reference_buffers[BufferRef('input', slot)]
        wide = ins.args[0].dtype == 'vpred64'
        ty = C_TYPES[access.dtype]
        ptr = f'((const {ty} *)arg_input_{slot})'
        pos = args[1]
        if ins.op == 'fold_vector_gather':
            bits = 64 if wide else 32
            e.lines.append(f'{pad}if (svptest_any({pg}, svcmpge_n_u{bits}({pg}, '
                           f'svreinterpret_u{bits}_s{bits}({pos}), {min(access.count, 1 << 31)}))) return {ATOMIC_BOUNDS_STATUS};')
            rhs = f'svld1_gather_s{bits}index_{access.dtype}({pg}, {ptr}, {pos})'
        else:
            suffix = ('sw_s64' if wide else '_s32') if access.dtype == 'i32' else '_'+access.dtype
            rhs = f'svld1{suffix}({pg}, {ptr}+{pos})'
    e.lines.append(f'{pad}{C_TYPES[dtype]} {ins.result.name} = {rhs};')


def vector_llvm(e, ins):
    from .atomic_codegen import _check
    from .atomic_memory import ATOMIC_BOUNDS_STATUS
    from .codegen import LLVM_TYPES
    pg, *a = [e.values[v.name] for v in ins.args]
    wide = ins.args[0].dtype == 'vpred64'
    lanes, bits = (2, 64) if wide else (4, 32)
    pred = f'<vscale x {lanes} x i1>'
    tag = f'nxv{lanes}'
    ty = LLVM_TYPES[ins.result.dtype]
    def call(name, ret, types, args):
        return e.temp(e.intrinsic(name, ret, types, args))
    if ins.op == 'fold_ordered_sum':
        dtype = ins.result.dtype
        result = call(f'llvm.aarch64.sve.fadda.{tag}{dtype}', ty,
                      [pred, ty, LLVM_TYPES['v'+dtype]], [pg, *a])
    else:
        slot = ins.attrs['slot']
        access = e.reference_buffers[BufferRef('input', slot)]
        elem, size = LLVM_TYPES[access.dtype], DTYPES[access.dtype]
        vec = f'<vscale x {lanes} x {elem}>'
        suffix = tag + access.dtype
        ptr = e.pointer('inputs', slot)
        if ins.op == 'fold_vector_gather':
            ints = f'<vscale x {lanes} x i{bits}>'
            splat = e.temp(f'insertelement {ints} poison, i{bits} {min(access.count, 1 << 31)}, i32 0')
            maskty = f'<vscale x {lanes} x i32>'
            limit = e.temp(f'shufflevector {ints} {splat}, {ints} poison, {maskty} zeroinitializer')
            bad = e.temp(f'icmp uge {ints} {a[0]}, {limit}')
            bad = e.temp(f'and {pred} {pg}, {bad}')
            any_bad = call(f'llvm.vector.reduce.or.{tag}i1', 'i1', [pred], [bad])
            _check(e, e.temp(f'xor i1 {any_bad}, true'), ATOMIC_BOUNDS_STATUS)
            ptrs = e.temp(f'getelementptr {elem}, ptr {ptr}, {ints} {a[0]}')
            pty = f'<vscale x {lanes} x ptr>'
            result = call(f'llvm.masked.gather.{suffix}.{tag}p0', vec,
                          [pty,'i32 immarg',pred,vec], [ptrs,str(size),pg,'zeroinitializer'])
        else:
            addr = e.temp(f'getelementptr {elem}, ptr {ptr}, i64 {a[0]}')
            result = call(f'llvm.masked.load.{suffix}.p0', vec, ['ptr','i32 immarg',pred,vec],
                          [addr,str(size),pg,'zeroinitializer'])
            if vec != ty:
                result = e.temp(f'sext {vec} {result} to {ty}')
    e.values[ins.result.name] = result
