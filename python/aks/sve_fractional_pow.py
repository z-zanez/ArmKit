"""FP32 polynomial for constant fractional powers of positive normal inputs."""
import math
import struct


def exponent(value):
    if value is None or not 0 < value < 1:
        return None
    value = struct.unpack('!f', struct.pack('!f', value))[0]
    return value if 0 < value < 1 else None


def symbol(value):
    bits = struct.unpack('!I', struct.pack('!f', value))[0]
    return f'__aks_sve_powf_c{bits:08x}'


def constants(program):
    found = set()
    def visit(body):
        for ins in body:
            if ins.op == 'arm_pow' and 'constant_exponent' in ins.attrs:
                found.add(ins.attrs['constant_exponent'])
            visit(ins.body)
    visit(program.setup)
    visit(program.body)
    return tuple(sorted(found))


def _literal(value):
    return struct.unpack('!f', struct.pack('!f', value))[0].hex() + 'f'


def _coefficients(value):
    # Chebyshev interpolation on [1, 2], converted to powers of x - 1.5.
    count = 8
    angles = [(j + .5) * math.pi / count for j in range(count)]
    samples = [(1.5 + .5 * math.cos(t)) ** value for t in angles]
    weights = [2. / count * math.fsum(y * math.cos(k * t)
               for y, t in zip(samples, angles)) for k in range(count)]
    weights[0] *= .5
    basis = [[1.], [0., 2.]]
    for k in range(2, count):
        term = [0.] + [4. * v for v in basis[-1]]
        for i, v in enumerate(basis[-2]):
            term[i] -= v
        basis.append(term)
    return [math.fsum(w * b[i] for w, b in zip(weights, basis) if i < len(b))
            for i in range(count)]


def definitions(values):
    if not values:
        return ''
    parts = ['''
static __attribute__((noinline, cold)) svfloat32_t
aks_fractional_repair(svfloat32_t x, svfloat32_t result, svbool_t bad, float y)
{
  return svsel_f32(bad, __aks_sve_powf(x, svdup_n_f32(y), bad), result);
}
''']
    for value in sorted(set(values)):
        coefficients = _coefficients(value)
        scales = ', '.join(_literal(coefficients[0] * 2. ** (e*value)) for e in range(-126,128))
        coefficients = [c / coefficients[0] for c in coefficients[1:]]
        polynomial = ['  svfloat32_t d2 = svmul_f32_x(pg, d, d);']
        polynomial += [f'  svfloat32_t p{i} = svmla_f32_x(pg, '
                       f'svdup_n_f32({_literal(coefficients[2*i])}), '
                       f'svdup_n_f32({_literal(coefficients[2*i+1])}), d);'
                       for i in range(3)]
        polynomial += ['  svfloat32_t low = svmla_f32_x(pg, p0, p1, d2);',
                       f'  svfloat32_t high = svmla_f32_x(pg, p2, svdup_n_f32({_literal(coefficients[6])}), d2);',
                       '  svfloat32_t correction = svmul_f32_x(pg, d,',
                       '      svmla_f32_x(pg, low, high, svmul_f32_x(pg, d2, d2)));']
        parts.append(f'''
__attribute__((visibility("hidden"), always_inline))
svfloat32_t {symbol(value)}(svfloat32_t x, svbool_t pg)
{{
  static const float scales[254] = {{{scales}}};
  svuint32_t raw = svreinterpret_u32(x);
  svbool_t ordinary = svand_b_z(pg, svcmpge_n_u32(pg, raw, 0x00800000u),
                                      svcmplt_n_u32(pg, raw, 0x7f800000u));
  svuint32_t safe = svsel_u32(ordinary, raw, svdup_n_u32(0x3f800000u));
  svfloat32_t mantissa = svreinterpret_f32(svorr_n_u32_x(pg,
      svand_n_u32_x(pg, safe, 0x7fffffu), 0x3f800000u));
  svfloat32_t d = svsub_n_f32_x(pg, mantissa, 1.5f);
{chr(10).join(polynomial)}
  svuint32_t index = svsub_n_u32_x(pg, svlsr_n_u32_x(pg, safe, 23), 1);
  svfloat32_t scale = svld1_gather_u32index_f32(pg, scales, index);
  svfloat32_t result = svmla_f32_x(pg, scale, scale, correction);
  svbool_t special = svbic_b_z(pg, pg, ordinary);
  if (svptest_any(pg, special))
    result = aks_fractional_repair(x, result, special, {_literal(value)});
  return result;
}}
''')
    return '\n'.join(parts)
