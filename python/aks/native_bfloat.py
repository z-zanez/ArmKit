"""Native BF16 packing under proven ranges and unchanged floating status."""
from dataclasses import replace

from .column_export import remap
from .lowering import Instruction
from .vector_phases import definitions, uses, walk


_ROUNDING = frozenset('constant arm_splat_i32 arm_half_bits arm_integer_select '
    'arm_integer_shift_left arm_integer_bit_or arm_reinterpret_i32 arm_integer_and '
    'arm_integer_add arm_shift_right_i32 arm_reinterpret_f32'.split())


def _clone(block, driver):
    names = {v: driver.value(v.dtype) for ins in walk(block) for v in definitions(ins)}
    def visit(items):
        return [replace(i, result=remap(i.result, names), args=remap(i.args, names),
                        attrs=remap(i.attrs, names), body=visit(i.body)) for i in items]
    return visit(block), names


def _prune_rounding(block, live_out):
    live, result = set(live_out), []
    for ins in reversed(block):
        if not ins.body and ins.op in _ROUNDING and ins.result not in live:
            continue
        live.difference_update(definitions(ins))
        live.update(uses(ins))
        result.append(ins)
    return list(reversed(result))


def _pairs(block, known):
    def constant(value):
        ins = known.get(value)
        if ins is not None and ins.op == 'constant':
            return ins.attrs['value']
        if ins is not None and ins.op == 'arm_splat_i32':
            return constant(ins.args[0])
        return None

    def source(value):
        ins = known.get(value)
        if ins is None or ins.op != 'arm_integer_select' or constant(ins.args[3]) != 0:
            return None
        pg, bits = ins.args[1], known.get(ins.args[2])
        if bits is None or bits.op != 'arm_half_bits' or bits.attrs.get('storage') != 'bf16':
            return None
        rounded = known.get(bits.args[1])
        if (rounded is None or not rounded.attrs.get('finite_bfloat_round')
                or rounded.attrs.get('finite_round_predicate') != pg or bits.args[0] != pg):
            return None
        return pg, rounded.attrs['finite_round_source']

    result, count = [], 0
    for ins in block:
        if ins.op == 'arm_integer_bit_or':
            left, high = source(ins.args[1]), known.get(ins.args[2])
            right = (source(high.args[1]) if high is not None and high.op == 'arm_integer_shift_left'
                     and constant(high.args[2]) == 16 else None)
            if left is not None and right is not None and left[0] == right[0]:
                mask = known.get(left[0])
                full = mask is not None and (mask.op == 'arm_full_predicate' or
                    (mask.op == 'arm_predicate' and mask.attrs.get('proven_full')))
                result.append(Instruction('arm_native_bfloat_pair', ins.result, (left[0], left[1], right[1]),
                                          attrs={'full_predicate': True} if full else {}))
                count += 1
                continue
        result.append(ins)
    return result, count


def pack_exp_consumers(driver, body):
    if 'sve-bf16' not in driver.target.features:
        return body
    known = {ins.result: ins for ins in walk(body) if ins.result is not None}
    prefix = []
    guard = driver.emit(prefix, 'arm_bfloat_sticky_guard', 'bool')
    selected = False

    def visit(block):
        nonlocal selected
        result = []
        for ins in block:
            if ins.op == 'if_values' and ins.attrs.get('math_group') == 'exp-values':
                count, split = len(ins.attrs['results']), ins.attrs['then_count']
                fast, pairs = _pairs(ins.body[:split], known)
                if pairs:
                    # abs(x) < 87 in this branch makes exp(x) normal in BF16.
                    # RNE with IXC already set introduces no new FPSR flags.
                    values, outputs = ins.args[1:1 + count], ins.attrs['results']
                    fast, names = _clone(_prune_rounding(fast, values), driver)
                    ordinary = driver.binary(result, 'and', ins.args[0], guard, 'bool')
                    slow, fallback = _clone([ins], driver)
                    result.append(Instruction('if_values',
                        args=(ordinary, *(names.get(v, v) for v in values), *(fallback[v] for v in outputs)),
                        attrs={'results': outputs, 'then_count': len(fast)}, body=fast + slow))
                    selected = True
                    continue
            # A changed then-arm must update its structural split index.
            if ins.op == 'if_values':
                split = ins.attrs['then_count']
                yes, no = visit(ins.body[:split]), visit(ins.body[split:])
                result.append(replace(ins, body=yes + no, attrs={**ins.attrs, 'then_count': len(yes)}))
            else:
                result.append(replace(ins, body=visit(ins.body)))
        return result

    result = visit(body)
    return prefix + result if selected else body


def historical_pair_source(source, backend):
    """Reproduce the old zero-initialized form of every full-mask conversion."""
    if backend == 'c':
        pair = r'bfcvt %0.h, %1/m, %2.s\n\tbfcvtnt %0.h, %1/m, %3.s"'
        start = r'__asm__ volatile(".arch_extension bf16\n\t'
        clear = r'mov %0.b, #0\n\t'
    else:
        pair = r'bfcvt $0.h, $1/m, $2.s\0Abfcvtnt $0.h, $1/m, $3.s"'
        start = r'asm sideeffect ".arch_extension bf16\0A'
        clear = r'mov $0.b, #0\0A'
    return source.replace(start + pair, start + clear + pair)


def emit_c(emitter, ins, depth):
    pad, name = '  ' * depth, ins.result.name
    if ins.op == 'arm_bfloat_sticky_guard':
        emitter.lines.extend((pad + f'uint64_t {name}_cr, {name}_sr;',
            pad + f'__asm__ volatile("mrs %0, fpcr\\n\\tmrs %1, fpsr" : "=r"({name}_cr), "=r"({name}_sr) :: "memory");',
            pad + f'bool {name} = {name}_cr == 0 && ({name}_sr & 16) != 0;'))
    else:
        pg, left, right = [v.name for v in ins.args]
        clear = '' if ins.attrs.get('full_predicate') else 'mov %0.b, #0\\n\\t'
        emitter.lines.extend((pad + f'svint32_t {name};',
            pad + '__asm__ volatile(".arch_extension bf16\\n\\t' + clear +
                  'bfcvt %0.h, %1/m, %2.s\\n\\tbfcvtnt %0.h, %1/m, %3.s"',
            pad + f' : "=&w"({name}) : "Upl"({pg}), "w"({left}), "w"({right}) : "memory");'))


def emit_llvm(emitter, ins):
    if ins.op == 'arm_bfloat_sticky_guard':
        cr = emitter.temp('call i64 asm sideeffect "mrs $0, fpcr", "=r,~{memory}"()')
        sr = emitter.temp('call i64 asm sideeffect "mrs $0, fpsr", "=r,~{memory}"()')
        zero = emitter.temp(f'icmp eq i64 {cr}, 0')
        bit = emitter.temp(f'and i64 {sr}, 16')
        sticky = emitter.temp(f'icmp ne i64 {bit}, 0')
        value = emitter.temp(f'and i1 {zero}, {sticky}')
    else:
        pg, left, right = [emitter.values[v.name] for v in ins.args]
        pg = emitter.temp(emitter.intrinsic('llvm.aarch64.sve.convert.to.svbool.nxv4i1',
                                           emitter.pb, [emitter.vp], [pg]))
        clear = '' if ins.attrs.get('full_predicate') else 'mov $0.b, #0\\0A'
        assembly = '.arch_extension bf16\\0A' + clear + 'bfcvt $0.h, $1/m, $2.s\\0Abfcvtnt $0.h, $1/m, $3.s'
        value = emitter.temp(f'call {emitter.vi} asm sideeffect "{assembly}", '
            f'"=&w,@3Upl,w,w,~{{memory}}"({emitter.pb} {pg}, {emitter.vf} {left}, {emitter.vf} {right})')
    emitter.values[ins.result.name] = value
