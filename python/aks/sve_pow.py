"""Licensed SVE powf helper shared by native C and LLVM artifacts."""
from pathlib import Path


def binary_exponent(node):
    if node.op == 'pow' and node.dtype.value in {'f32', 'f64'}:
        base, exponent = node.args
        if (base.op == 'constant' and not base.shape and base.attr('value') == 2.0
                and exponent.op == 'cast' and exponent.args[0].dtype.value in {'i8', 'u8', 'i32'}):
            return exponent.args[0]
    return None


def source(constants=()):
    from .sve_fractional_pow import definitions
    return (Path(__file__).parent / 'native' / 'sve-pow.h').read_text() + definitions(constants)


def c_helpers(program):
    def contains(block):
        return any(i.op == 'arm_pow' or contains(i.body) for i in block)
    from .sve_fractional_pow import constants
    return [source(constants(program))] if contains(program.setup) or contains(program.body) else []


def emit_llvm(emitter, ins):
    vf, vp, pb = '<vscale x 4 x float>', '<vscale x 4 x i1>', '<vscale x 16 x i1>'
    predicate, x, y = [emitter.values[a.name] for a in ins.args]
    mask = emitter.temp(emitter.intrinsic('llvm.aarch64.sve.convert.to.svbool.nxv4i1', pb, [vp], [predicate]))
    if 'constant_exponent' in ins.attrs:
        from .sve_fractional_pow import symbol
        name = symbol(ins.attrs['constant_exponent'])
        emitter.declarations.add(f'declare aarch64_sve_vector_pcs {vf} @{name}({vf}, {pb})')
        emitter.values[ins.result.name] = emitter.temp(
            f'call aarch64_sve_vector_pcs {vf} @{name}({vf} {x}, {pb} {mask})')
        return
    emitter.declarations.add(f'declare aarch64_sve_vector_pcs {vf} @__aks_sve_powf({vf}, {vf}, {pb})')
    value = emitter.temp(f'call aarch64_sve_vector_pcs {vf} @__aks_sve_powf({vf} {x}, {vf} {y}, {pb} {mask})')
    emitter.values[ins.result.name] = value
