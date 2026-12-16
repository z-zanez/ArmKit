"""Two native emitters for shared Arm vector/ZA instructions."""

from dataclasses import replace
import math

from .codegen import CEmitter, LLVMEmitter, LLVM_TYPES
from .sme_outline import tile_regions, stream_regions, ordinary_driver, coalesce_preparation
from .sve_math import exp_notice, log_notice, tanh_notice
from .sve_trigonometry import trig_notice
from .sve_pow import c_helpers as pow_helpers
from . import vector_phases


def _interval_predicates(program):
    """Keep proven interval expressions and their logical inputs visible to LLVM."""
    definitions, seeds = {}, []

    def visit(block):
        for ins in block:
            if ins.result is not None:
                definitions[ins.result.name] = ins
            if ins.op == 'arm_logical_or' and 'unsigned_interval' in ins.attrs:
                seeds.append(ins.result.name)
            visit(ins.body)

    visit(program.setup)
    visit(program.body)
    preserved = set()
    while seeds:
        name = seeds.pop()
        ins = definitions.get(name)
        if name in preserved or ins is None or ins.op not in {
                'arm_logical_and', 'arm_logical_or', 'arm_logical_xor', 'arm_logical_not'}:
            continue
        preserved.add(name)
        seeds.extend(value.name for value in ins.args if value.dtype == 'vpred')
    return preserved


def _trig_stage(ins):
    stage = ins.attrs['stage']
    if type(stage) is not int or not 0 <= stage <= 7:
        raise ValueError('SVE trigonometric stage must be an immediate in [0, 7]')
    return stage


def _gather_stride_bounds(ins):
    extent = ins.attrs.get('index_extent')
    if extent is None:
        return None
    # Lowering proves active indices lie in [0, extent). Inactive lanes remain
    # masked. Keep wide addressing when their element displacements may overflow.
    span = max(1, extent - 1)
    return -(2**31 // span), (2**31 - 1) // span


def _streaming_load(ins):
    value = ins.attrs.get('nontemporal', False)
    if type(value) is not bool:
        raise ValueError('nontemporal load hint must be a boolean')
    return value


def _gather_inactive_values(program):
    """Keep zeroing hardware loads from acquiring redundant lane selections."""
    zeros = set()
    for ins in vector_phases.walk([*program.setup, *program.body]):
        if ins.op == 'constant' and ins.result is not None:
            value = ins.attrs['value']
            if value == 0 and math.copysign(1, value) > 0:
                zeros.add(ins.result.name)
        elif ins.op in {'arm_splat', 'arm_splat_i32'} and ins.args[0].name in zeros:
            zeros.add(ins.result.name)

    def walk(block):
        result = []
        for ins in block:
            storage = ins.attrs.get('storage')
            if (ins.op == 'arm_gather' and storage in {'f32', 'i32'}
                    and ins.attrs.get('memory_storage', storage) == storage):
                attrs = {**ins.attrs, 'hardware_masked_index': True}
                if ins.args[2].name in zeros:
                    attrs['zero_fallback'] = True
                ins = replace(ins, attrs=attrs)
            if ins.body:
                ins = replace(ins, body=walk(ins.body))
            result.append(ins)
        return result

    return replace(program, setup=walk(program.setup), body=walk(program.body))


def _reuse_full_predicate_extents(instructions):
    """Share a dominating full-mask extent inside one lexical block only."""
    representative = None
    result = []
    for ins in instructions:
        if (ins.op == 'arm_predicate' and ins.attrs.get('proven_full')
                and len(ins.args) == 1 and ins.result.dtype == 'vpred'):
            if representative is None:
                representative = ins.args[0]
            elif ins.args[0] != representative:
                ins = replace(ins, args=(representative,))
        result.append(ins)
    return result


def _pointwise_full_predicates(program):
    """Consume full-mask proofs only for pure coordinatewise FP32 expressions."""
    from .pointwise_groups import eligible

    if (program.schedule.matrix_engine != 'sve' or program.schedule.math_mode != 'strict'
            or type(program.sve_bits) is not int or program.sve_bits <= 0
            or not eligible(program.kernel)):
        return program

    def walk(block):
        result = []
        for ins in block:
            if (ins.op == 'arm_predicate' and ins.attrs.get('proven_full')
                    and len(ins.args) == 1 and ins.result.dtype == 'vpred'):
                ins = replace(ins, op='arm_full_predicate', args=())
            if ins.body:
                ins = replace(ins, body=walk(ins.body))
            result.append(ins)
        return result

    return replace(program, setup=walk(program.setup), body=walk(program.body))


def _local_scratch(program):
    # Exclusive whole-call branches have no persistent preparation. A small
    # frame lets the native compiler see that the temporary cannot escape.
    from math import prod
    if (not program.setup and 0 < program.workspace_bytes <= 2048
            and sum(prod(out.shape) * out.dtype.itemsize for out in program.kernel.outputs) <= 32768
            and (program.workspace_plan or {}).get('policy') == 'exclusive-private-programs'):
        return program.workspace_bytes
    return 0


class ArmCEmitter(CEmitter):
    _legacy_predicate_extents = False

    def source_halfs(self, ins, a, depth):
        pg, position, stride = a
        pad, name = '  ' * depth, ins.result.name + '_bits'
        source = f'((const uint16_t *)arg_input_{ins.attrs["input"]} + {position})'
        self.lines += [f'{pad}svuint16_t {name} = svdup_n_u16(0);',
                       f'{pad}if ({stride} == 1) {{',
                       f'{pad}  {name} = svld1_u16({pg}, {source});',
                       f'{pad}}} else {{',
                       f'{pad}  for (uint32_t lane = 0; lane < svcnth(); ++lane) {{',
                       f'{pad}    svbool_t chosen = svcmpeq_n_u16({pg}, svindex_u16(0, 1), (uint16_t)lane);',
                       f'{pad}    if (svptest_any(svptrue_b16(), chosen)) {{',
                       f'{pad}      uint16_t loaded;',
                       f'{pad}      __builtin_memcpy(&loaded, {source} + (int64_t)lane * {stride}, 2);',
                       f'{pad}      {name} = svsel_u16(chosen, svdup_n_u16(loaded), {name});',
                       f'{pad}    }}', f'{pad}  }}', f'{pad}}}']
        suffix = 'bf16' if ins.result.dtype == 'vbf16' else 'f16'
        return f'svreinterpret_{suffix}_u16({name})'

    def gather(self, ins, a, depth):
        predicate, index, fallback, stride = a[:4]
        storage = ins.attrs['storage']
        raw_bits = ins.attrs.get('raw_bits', False)
        if raw_bits and (storage not in {'f16', 'bf16'} or ins.result.dtype != 'vi32'):
            raise ValueError('raw half gather requires half storage and integer lanes')
        memory_storage = ins.attrs.get('memory_storage', storage)
        ty = {'f32': 'float', 'f16': 'uint16_t', 'bf16': 'uint16_t', 'i32': 'int32_t',
              'i8': 'int8_t', 'u8': 'uint8_t', 'bool': 'uint8_t'}[memory_storage]
        if 'table' in ins.attrs:
            source = f"(const {ty} *){ins.attrs['table']}"
        elif ins.attrs.get('dynamic_workspace'):
            source = f"(const {ty} *)((const uint8_t *)workspace + {a[4]})"
        else:
            source = (f"(const {ty} *)((const uint8_t *)workspace + {ins.attrs['workspace']})"
                      if 'workspace' in ins.attrs else f"(const {ty} *)arg_input_{ins.attrs['input']}")
        if ins.attrs.get('affine_view') or ins.attrs.get('input_offset'):
            source = f'(({source}) + {a[4]})'
        load = {'f32': 'svld1_gather_s32index_f32', 'i32': 'svld1_gather_s32index_s32',
                'i8': 'svld1sb_gather_s32offset_s32', 'u8': 'svld1ub_gather_s32offset_s32',
                'bool': 'svld1ub_gather_s32offset_s32', 'f16': 'svld1uh_gather_s32index_u32',
                'bf16': 'svld1uh_gather_s32index_u32'}[memory_storage]
        streaming_gather = getattr(self, 'fa64_stream', False) or ins.attrs.get('fa64_direct', False)
        if streaming_gather:
            from .fa64_gather import operation
            load = operation(memory_storage)
            if ins.attrs.get('fa64_read_bytes', 0) > 0:
                load += '_read'
        suffix = 's32' if raw_bits else ('b' if storage == 'bool' else ('f32' if storage in {'f32', 'f16', 'bf16'} else 's32'))

        def finish(value):
            return value if ins.attrs.get('zero_fallback') else f'svsel_{suffix}({predicate}, {value}, {fallback})'

        def vector_load(offsets, contiguous=False):
            if contiguous:
                plain = {'f32': 'svld1_f32', 'i32': 'svld1_s32', 'i8': 'svld1sb_s32',
                         'u8': 'svld1ub_s32', 'bool': 'svld1ub_s32',
                         'f16': 'svld1uh_u32', 'bf16': 'svld1uh_u32'}[memory_storage]
                value = f'{plain}({predicate}, {source})'
            else:
                span = ins.attrs.get('fa64_read_bytes', 0)
                extra = f', {span}ULL' if streaming_gather and span > 0 else ''
                value = f"{load}({predicate}, {source}, {offsets}{extra})"
            if raw_bits:
                value = f'svreinterpret_s32_u32({value})'
            elif memory_storage == 'f16':
                value = f'svcvt_f32_f16_x({predicate}, svreinterpret_f16_u32({value}))'
            elif memory_storage == 'bf16':
                value = f'svreinterpret_f32_u32(svlsl_n_u32_x({predicate}, {value}, 16))'
            elif memory_storage == 'f32' and storage in {'f16', 'bf16'}:
                value = (self.half_round(predicate, value) if storage == 'f16'
                         else f'aks_bfloat_round({predicate}, {value})')
            if storage == 'bool':
                value = f"svcmpne_n_s32({predicate}, {value}, 0)"
            return value

        if ins.attrs.get('unit_stride'):
            if not (ins.attrs.get('affine_view') or ins.attrs.get('dynamic_workspace')):
                raise ValueError('unit-stride proof requires an affine view or workspace address')
            return finish(vector_load(index, True))
        value = vector_load(index, ins.attrs.get('affine_view', False))
        if stride == '1' and not ins.attrs.get('non_unit_stride'):
            return finish(value)
        name = ins.result.name + '_gather'
        vector_type = {'f32': 'svfloat32_t', 's32': 'svint32_t', 'b': 'svbool_t'}[suffix]
        pad = '  ' * depth
        unit_test = '0' if ins.attrs.get('non_unit_stride') else f'{stride} == 1'
        self.lines += [f'{pad}{vector_type} {name} = {fallback};',
                       f'{pad}if ({unit_test}) {{',
                       f'{pad}  {name} = {finish(value)};']
        bounds = _gather_stride_bounds(ins)
        if bounds is not None:
            low, high = bounds
            scaled = name + '_offsets'
            self.lines += [f'{pad}}} else if ({stride} >= {low}LL && {stride} <= {high}LL) {{',
                           f'{pad}  svint32_t {scaled} = svmul_n_s32_x({predicate}, {index}, (int32_t){stride});',
                           f'{pad}  {name} = {finish(vector_load(scaled))};']
        self.lines += [f'{pad}}} else {{',
                       f'{pad}  for (uint32_t lane = 0; lane < svcntw(); ++lane) {{',
                       f'{pad}    svbool_t chosen = svcmpeq_n_u32({predicate}, svindex_u32(0, 1), lane);',
                       f'{pad}    if (svptest_any({predicate}, chosen)) {{',
                       f'{pad}      int64_t position = (int64_t)svlastb_s32(chosen, {index}) * {stride};',
                       f'{pad}      {ty} loaded = ({source})[position];']
        scalar = 'loaded'
        if raw_bits:
            scalar = '(int32_t)loaded'
        elif memory_storage == 'bf16':
            scalar = 'aks_bf16_decode(loaded)'
        elif memory_storage == 'f16':
            self.lines += [f'{pad}      _Float16 half_value;',
                           f'{pad}      __builtin_memcpy(&half_value, &loaded, 2);']
            scalar = '(float)half_value'
        elif memory_storage == 'f32' and storage in {'f16', 'bf16'}:
            scalar = ('(float)(_Float16)loaded' if storage == 'f16'
                      else 'aks_bf16_decode(aks_bf16_encode((double)loaded))')
        broadcast = 'svdup_n_b32(loaded != 0)' if storage == 'bool' else f'svdup_n_{suffix}({scalar})'
        self.lines += [f'{pad}      {name} = svsel_{suffix}(chosen, {broadcast}, {name});',
                       f'{pad}    }}', f'{pad}  }}', f'{pad}}}']
        return name

    def vector_cast(self, ins, a):
        predicate, value = a
        source, target = ins.attrs["source"], ins.attrs["target"]
        if target in {"f16", "bf16"}:
            if source not in {"f16", "bf16", "f32"}:
                value = f"svcvt_f32_s32_x({predicate}, {value})"
            return self.half_round(predicate, value) if target == 'f16' else f'aks_bfloat_round({predicate}, {value})'
        if source in {"f16", "bf16"}: source = "f32"
        if source == target: return value
        if target == "f32":
            return f"svcvt_f32_s32_x({predicate}, {value})"
        if source == "f32":
            mode = {"nearest_even": "n", "trunc": "z", "floor": "m", "ceil": "p"}[ins.attrs["rounding"]]
            value = f"svrint{mode}_f32_x({predicate}, {value})"
            if target in {"i8", "u8"}:
                lo, hi = (-128, 127) if target == "i8" else (0, 255)
                value = f"svmin_n_f32_x({predicate}, svmax_n_f32_x({predicate}, {value}, {lo}.0f), {hi}.0f)"
            return f"svcvt_s32_f32_x({predicate}, {value})"
        if target == "i8":
            return f"svasr_n_s32_x({predicate}, svlsl_n_s32_x({predicate}, {value}, 24), 24)"
        if target == "u8":
            return f"svand_n_s32_x({predicate}, {value}, 255)"
        return value

    @staticmethod
    def half_round(predicate, value):
        return f"svcvt_f32_f16_x({predicate}, svcvt_f16_f32_x({predicate}, {value}))"

    def bfloat_helpers(self, program):
        helpers = super().bfloat_helpers(program)
        if not helpers: return []
        if any(ins.attrs.get('shared_za') for ins in stream_regions(program)):
            # An outlined scalar conversion otherwise forces a lazy ZA save.
            helpers = [line.replace('static inline ', 'static inline __attribute__((always_inline)) ')
                       for line in helpers]
        if any(ins.attrs.get('retained_loop') for ins in stream_regions(program)):
            helpers = [line.replace(') {', ') __arm_streaming_compatible {')
                       if line.startswith('static inline ') else line for line in helpers]
        # This integer-only conversion is legal in either SVE mode. Keeping
        # that contract explicit avoids SM switches and lazy ZA saves at a
        # conversion call inside a matrix consumer.
        def rounding(name, scalar_cast=False, encoded=False):
            result_type = 'svint32_t' if encoded else 'svfloat32_t'
            declaration = (f'static inline __attribute__((always_inline)) {result_type} '
                           f'{name}(svbool_t pg, svfloat32_t value) __arm_streaming_compatible {{'
                           if stream_regions(program) else
                           f'static inline {result_type} {name}(svbool_t pg, svfloat32_t value) {{')
            nan = (['  svbool_t nan = svcmpuo_f32(pg, value, value);'] if scalar_cast else
                   ['  svuint32_t magnitude = svand_n_u32_x(pg, bits, 0x7fffffff);',
                    '  svbool_t nan = svcmpgt_n_u32(pg, magnitude, 0x7f800000);'])
            output = ('svreinterpret_s32_u32(svlsr_n_u32_x(pg, svsel_u32(nan, quiet, rounded), 16))'
                      if encoded else 'svreinterpret_f32_u32(svand_n_u32_x(pg, svsel_u32(nan, quiet, rounded), 0xffff0000))')
            return [declaration, '  svuint32_t bits = svreinterpret_u32_f32(value);', *nan,
                '  svuint32_t lsb = svand_n_u32_x(pg, svlsr_n_u32_x(pg, bits, 16), 1);',
                '  svuint32_t rounded = svadd_u32_x(pg, svadd_n_u32_x(pg, bits, 0x7fff), lsb);',
                '  svuint32_t quiet = svorr_n_u32_x(pg, bits, 0x00400000);',
                f'  return {output};', '}']
        result = helpers + rounding('aks_bfloat_round')
        if any(ins.op == 'arm_bfloat_round' and ins.attrs.get('scalar_cast')
               for ins in vector_phases.walk([*program.setup, *program.body])):
            result += rounding('aks_bfloat_cast_round', scalar_cast=True)
        encodings = [ins for ins in vector_phases.walk([*program.setup, *program.body])
                     if ins.op == 'arm_bfloat_encode']
        if any(ins.attrs.get('scalar_cast', True) for ins in encodings):
            result += rounding('aks_bfloat_cast_bits', scalar_cast=True, encoded=True)
        if any(not ins.attrs.get('scalar_cast', True) for ins in encodings):
            result += rounding('aks_bfloat_bits', encoded=True)
        return result

    def prepare_program(self, program):
        """Whole-program IR frontier shared with bounded work inspection."""
        from .za_export import fold
        program = fold(program)
        program = coalesce_preparation(program)
        if getattr(self, 'outline_reuse', True):
            from .outline_reuse import prepare
            program = prepare(program)
        from .half_conversion import fuse_bfloat_encodings
        return fuse_bfloat_encodings(program, integer_nan=True)

    def emit(self, program):
        return self.emit_prepared(self.prepare_program(program))

    def emit_prepared(self, program):
        signature = "void **inputs, void **outputs, const int64_t *strides, void *restrict workspace"
        bfloat = program.schedule.bf16_mode == 'sme-standard' and program.sve_bits is None
        self.lines = ['#include <arm_sme.h>', '#include <arm_sve.h>', '#include <arm_neon.h>', '#include <stdint.h>', '#include <stdbool.h>',
                      '#include <math.h>'] + self.extrema_helpers(program) + self.cast_helpers(program) + self.bfloat_helpers(program)
        self.lines += exp_notice(program, '//') + log_notice(program, '//') + tanh_notice(program, '//') + trig_notice(program, '//')
        self.lines += pow_helpers(program)
        regions = tile_regions(program)
        self.tile_names = {id(ins): f'aks_sme_tile_{i}' for i, ins in enumerate(regions)}
        streams = stream_regions(program)
        from .outline_reuse import helpers
        self.stream_names, streams = helpers(streams)
        self.fa64_stream = False
        from .region_sme import matrix_features
        if 'sme-fa64' in matrix_features(program):
            from .fa64_gather import helpers as gather_helpers
            self.lines += gather_helpers()
        shared_za = any(ins.attrs.get('shared_za') for ins in streams)
        for ins in regions:
            args = ''.join(f', int64_t {v.name}' for v in ins.args)
            self.lines += ['__attribute__((noinline))',
                f'static void {self.tile_names[id(ins)]}({signature}{args}) __arm_streaming __arm_inout("za") {{']
            self.parameters(program)
            self.block(ins.body, 1)
            self.lines.append('}')
        for ins in streams:
            args = ''.join(f', int64_t {v.name}' for v in ins.args)
            ownership = '' if ins.attrs.get('shared_za') else '__arm_new("za") '
            contract = ' __arm_inout("za")' if ins.attrs.get('shared_za') else ''
            result_type = 'int' if ins.attrs.get('returns_status') else 'void'
            self.lines += ['__arm_locally_streaming ' + ownership + '__attribute__((noinline))',
                          f'static {result_type} {self.stream_names[id(ins)]}({signature}{args}){contract} {{']
            self.parameters(program)
            self.fa64_stream = bool(ins.attrs.get('retained_loop'))
            self.block(ins.body, 1)
            self.fa64_stream = False
            if ins.attrs.get('returns_status'):
                self.lines.append('  return 0;')
            self.lines.append('}')
        ordinary_body = ordinary_driver(program)
        self.lines += (['__arm_new("za") __attribute__((noinline))'] if shared_za else
                       [] if ordinary_body else ['__arm_locally_streaming __arm_new("za")']) + [
                       ('__attribute__((noinline)) ' if bfloat else '') + f'static int aks_sme_body({signature}) {{']
        local = _local_scratch(program)
        if local:
            self.lines += [f'  unsigned char aks_local[{local}] __attribute__((aligned(64)));',
                           '  workspace = aks_local;']
        self.parameters(program)
        self.block(program.body, 1)
        self.lines += ['  return 0;', '}', f'int aks_kernel({signature}) {{']
        self.parameters(program)
        self.block(program.setup, 1)
        if bfloat:
            # Preserve caller state; select standard BF16 and positive default NaNs.
            self.lines += ['  uint64_t aks_saved_fpcr;',
                '  __asm__ volatile("mrs %0, fpcr" : "=r"(aks_saved_fpcr) :: "memory");',
                '  uint64_t aks_bfloat_fpcr = aks_saved_fpcr & ~UINT64_C(8194);',
                '  if (aks_saved_fpcr != aks_bfloat_fpcr)',
                '    __asm__ volatile("msr fpcr, %0\\n\\tisb" :: "r"(aks_bfloat_fpcr) : "memory");',
                '  int aks_status = aks_sme_body(inputs, outputs, strides, workspace);',
                '  if (aks_saved_fpcr != aks_bfloat_fpcr)',
                '    __asm__ volatile("msr fpcr, %0\\n\\tisb" :: "r"(aks_saved_fpcr) : "memory");',
                '  return aks_status;']
        else:
            self.lines += ['  return aks_sme_body(inputs, outputs, strides, workspace);']
        self.lines += ['}',
                       f'uint64_t aks_workspace_size(void) {{ return {program.workspace_bytes}; }}']
        return '\n'.join(self.lines) + '\n'

    def block(self, instructions, depth):
        if not self._legacy_predicate_extents:
            instructions = _reuse_full_predicate_extents(instructions)
        for ins in instructions:
            if ins.op == 'arm_pow':
                predicate, x, y = [a.name for a in ins.args]
                if 'constant_exponent' in ins.attrs:
                    from .sve_fractional_pow import symbol
                    call = f'{symbol(ins.attrs["constant_exponent"])}({x}, {predicate})'
                else:
                    call = f'__aks_sve_powf({x}, {y}, {predicate})'
                self.lines.append('  ' * depth + f'svfloat32_t {ins.result.name} = {call};')
                continue
            if ins.op in {'arm_native_bfloat_pair', 'arm_bfloat_sticky_guard'}:
                from .native_bfloat import emit_c
                emit_c(self, ins, depth)
                continue
            if ins.op in {'arm_column_export_guard', 'arm_fp16_ieee_guard', 'arm_half_stream_guard'}:
                mask = 8194 if ins.op == 'arm_column_export_guard' else 67108864
                if ins.op == 'arm_half_stream_guard':
                    mask |= (3 << 22) | (1 << 19) | 3
                pad, name = '  ' * depth, ins.result.name
                self.lines.extend((pad + f'uint64_t {name}_fpcr;',
                    pad + f'__asm__ volatile("mrs %0, fpcr" : "=r"({name}_fpcr) :: "memory");',
                    pad + f'bool {name} = ({name}_fpcr & UINT64_C({mask})) == 0;'))
                continue
            if ins.op == 'arm_stream_prefetch':
                from .stream_prefetch import emit_c
                emit_c(self, ins, depth)
                continue
            if ins.op.startswith('arm_f64_'):
                from .sve_fp64_codegen import emit_c
                emit_c(self, ins, depth)
                continue
            if not ins.op.startswith("arm_"):
                super().block([ins], depth)
                continue
            pad = "  " * depth
            a = [v.name for v in ins.args]
            op = ins.op[4:]
            if op in {'stream', 'tile'}:
                args = ', '.join(['inputs', 'outputs', 'strides', 'workspace'] + a)
                name = (self.stream_names if op == 'stream' else self.tile_names)[id(ins)]
                if ins.attrs.get('returns_status'):
                    self.lines += [pad + '{', f'{pad}  int aks_stream_status = {name}({args});',
                                   pad + '  if (aks_stream_status) return aks_stream_status;', pad + '}']
                    continue
                if ins.attrs.get('bf16_mode') == 'sme-standard':
                    self.lines += [pad + '{', pad + '  uint64_t aks_saved_fpcr;',
                        pad + '  __asm__ volatile("mrs %0, fpcr" : "=r"(aks_saved_fpcr) :: "memory");',
                        pad + '  uint64_t aks_bfloat_fpcr = aks_saved_fpcr & ~UINT64_C(8194);',
                        pad + '  if (aks_saved_fpcr != aks_bfloat_fpcr)',
                        pad + '    __asm__ volatile("msr fpcr, %0\\n\\tisb" :: "r"(aks_bfloat_fpcr) : "memory");',
                        f'{pad}  {name}({args});',
                        pad + '  if (aks_saved_fpcr != aks_bfloat_fpcr)',
                        pad + '    __asm__ volatile("msr fpcr, %0\\n\\tisb" :: "r"(aks_saved_fpcr) : "memory");',
                        pad + '}']
                else:
                    self.lines.append(f'{pad}{name}({args});')
                continue
            if op == "za_zero":
                self.lines.append(pad + (f"svzero_mask_za({ins.attrs['mask']});" if 'mask' in ins.attrs else "svzero_za();"))
                continue
            if op in ('za_workspace_load_horizontal', 'za_workspace_store_vertical', 'za_workspace_store_horizontal'):
                operation = {'za_workspace_load_horizontal': 'svld1_hor_za32',
                             'za_workspace_store_vertical': 'svst1_ver_za32',
                             'za_workspace_store_horizontal': 'svst1_hor_za32'}[op]
                self.lines.append(f"{pad}{operation}({ins.attrs['tile']}, (uint32_t){a[2]}, {a[0]}, ((uint32_t *)workspace + {a[1]}));")
                continue
            if op == 'hint_read':
                prefix = f"arg_input_{ins.attrs['input']}" if 'input' in ins.attrs else "workspace"
                self.lines.append(f"{pad}__builtin_prefetch((const uint8_t *){prefix} + {a[0]}, 0, {ins.attrs['locality']});")
                continue
            if op in ('za_write', 'za_write_i32'):
                suffix = 's32' if op.endswith('i32') else 'f32'
                self.lines.append(f"{pad}svwrite_hor_za32_{suffix}_m({ins.attrs['tile']}, (uint32_t){a[1]}, {a[0]}, {a[2]});")
                continue
            if op == "mopa":
                self.lines.append(f"{pad}svmopa_za32_f32_m({ins.attrs['tile']}, {', '.join(a)});")
                continue
            if op == "mopa_i8":
                self.lines.append(f"{pad}svmopa_za32_s8_m({ins.attrs['tile']}, {', '.join(a)});")
                continue
            if op == 'mopa_f16':
                self.lines.append(f"{pad}svmopa_za32_f16_m({ins.attrs['tile']}, {', '.join(a)});")
                continue
            if op == 'bf16_pair_pipeline':
                from .bf16_pair_pipeline import c_inline
                self.lines.append(pad+c_inline(ins))
                continue
            if op == 'mopa_bf16':
                self.lines.append(f"{pad}svmopa_za32_bf16_m({ins.attrs['tile']}, {', '.join(a)});")
                continue
            if op == "store_i32":
                self.lines.append(f"{pad}svst1_s32({a[0]}, (int32_t *)arg_output_{ins.attrs['output']} + {a[1]}, {a[2]});")
                continue
            if op == "store_byte":
                self.lines.append(f"{pad}svst1b_s32({a[0]}, (int8_t *)arg_output_{ins.attrs['output']} + {a[1]}, {a[2]});")
                continue
            if op == 'store_packed_bytes':
                self.lines.append(f"{pad}svst1_s8({a[0]}, (int8_t *)arg_output_{ins.attrs['output']} + {a[1]}, {a[2]});")
                continue
            if op == "store_bool":
                self.lines.append(f"{pad}svst1b_u32({a[0]}, (uint8_t *)arg_output_{ins.attrs['output']} + {a[1]}, svsel_u32({a[2]}, svdup_n_u32(1), svdup_n_u32(0)));")
                continue
            if op == 'store_pair':
                suffix, ty = ('f32', 'float') if ins.args[2].dtype == 'vf32' else ('s32', 'int32_t')
                ptr = f"({ty} *)arg_output_{ins.attrs['output']} + {a[1]}"
                self.lines.append(f"{pad}svst2_{suffix}({a[0]}, {ptr}, svcreate2_{suffix}({a[2]}, {a[3]}));")
                continue
            if op == "store":
                self.lines.append(f"{pad}svst1_f32({a[0]}, (float *)arg_output_{ins.attrs['output']} + {a[1]}, {a[2]});")
                continue
            if op == "store_half":
                value = f"svreinterpret_u32_f16(svcvt_f16_f32_x({a[0]}, {a[2]}))"
                self.lines.append(f"{pad}svst1h_u32({a[0]}, (uint16_t *)arg_output_{ins.attrs['output']} + {a[1]}, {value});")
                continue
            if op == "store_bfloat":
                value = f"svlsr_n_u32_x({a[0]}, svreinterpret_u32_f32({a[2]}), 16)"
                self.lines.append(f"{pad}svst1h_u32({a[0]}, (uint16_t *)arg_output_{ins.attrs['output']} + {a[1]}, {value});")
                continue
            if op == "workspace_store":
                self.lines.append(f"{pad}svst1_f32({a[0]}, (float *)workspace + {a[1]}, {a[2]});")
                continue
            if op == "workspace_store_i32":
                self.lines.append(f"{pad}svst1_s32({a[0]}, (int32_t *)workspace + {a[1]}, {a[2]});")
                continue
            if op == 'workspace_store_half_bits':
                self.lines.append(f"{pad}svst1h_s32({a[0]}, (int16_t *)workspace + {a[1]}, {a[2]});")
                continue
            if op == "scatter_store" and ins.attrs['storage'] == 'i8':
                base = f"(int8_t *)workspace + {ins.attrs['workspace']}"
                self.lines.append(f"{pad}svst1b_scatter_s32offset_s32({a[0]}, {base}, {a[1]}, {a[2]});")
                continue
            if op == "scatter_store":
                suffix, ty = ('f32', 'float') if ins.attrs['storage'] == 'f32' else ('s32', 'int32_t')
                base = f"({ty} *)((uint8_t *)workspace + {ins.attrs['workspace']})"
                self.lines.append(f"{pad}svst1_scatter_s32index_{suffix}({a[0]}, {base}, {a[1]}, {a[2]});")
                continue
            if op == 'output_scatter_store':
                storage = ins.attrs['storage']
                if storage in {'i8', 'u8'}:
                    base = f"(int8_t *)arg_output_{ins.attrs['output']} + {a[1]}"
                    self.lines.append(f"{pad}svst1b_scatter_s32offset_s32({a[0]}, {base}, {a[2]}, {a[3]});")
                    continue
                if storage == 'bool':
                    base = f"(uint8_t *)arg_output_{ins.attrs['output']} + {a[1]}"
                    value = f"svsel_u32({a[3]}, svdup_n_u32(1), svdup_n_u32(0))"
                    self.lines.append(f"{pad}svst1b_scatter_s32offset_u32({a[0]}, {base}, {a[2]}, {value});")
                    continue
                if storage in {'f16', 'bf16'}:
                    base = f"(uint16_t *)arg_output_{ins.attrs['output']} + {a[1]}"
                    # Scalar BF16 output conversion also quiets signaling NaNs.
                    value = (f"svreinterpret_u32_f16(svcvt_f16_f32_x({a[0]}, {a[3]}))" if storage == 'f16'
                             else f"svlsr_n_u32_x({a[0]}, svreinterpret_u32_f32(aks_bfloat_round({a[0]}, {a[3]})), 16)")
                    self.lines.append(f"{pad}svst1h_scatter_s32index_u32({a[0]}, {base}, {a[2]}, {value});")
                    continue
                suffix, ty = ('f32', 'float') if ins.attrs['storage'] == 'f32' else ('s32', 'int32_t')
                base = f"({ty} *)arg_output_{ins.attrs['output']} + {a[1]}"
                self.lines.append(f"{pad}svst1_scatter_s32index_{suffix}({a[0]}, {base}, {a[2]}, {a[3]});")
                continue
            if op == "predicate": expr = f"svwhilelt_b32((int64_t)0, {a[0]})"
            elif op == "full_predicate": expr = "svptrue_b32()"
            elif op == 'index_i32': expr = f'svindex_s32({a[0]}, {a[1]})'
            elif op == 'table_i32': expr = f'svtbl_s32({a[0]}, svreinterpret_u32_s32({a[1]}))'
            elif op == 'ext_f32': expr = f'svext_f32({a[0]}, {a[1]}, {ins.attrs["shift"]})'
            elif op == 'table2_i32': expr = f'svtbl2_s32(svcreate2_s32({a[0]}, {a[1]}), svreinterpret_u32_s32({a[2]}))'
            elif op in {'zip_i32', 'unzip_i32'}:
                half = ins.attrs['half']
                if half not in (0, 1): raise ValueError('zip half must be 0 or 1')
                operation = 'zip' if op == 'zip_i32' else 'uzp'
                expr = f'sv{operation}{half + 1}_s32({a[0]}, {a[1]})'
            elif op in {"lane_predicate", "lane_before"}:
                compare = 'eq' if op == 'lane_predicate' else 'lt'
                expr = f"svcmp{compare}_n_u32({a[0]}, svindex_u32(0, 1), (uint32_t){a[1]})"
            elif op == "any": expr = f"svptest_any(svptrue_b32(), {a[0]})"
            elif op == 'count_true': expr = f"svcntp_b32({a[0]}, {a[1]})"
            elif op in {'masked_mla_i32', 'masked_add_i32'}:
                operation = 'mla' if op == 'masked_mla_i32' else 'add'
                expr = f"sv{operation}_s32_m({', '.join(a)})"
            elif op == 'prefix_until':
                cutoff = 'brka' if ins.attrs['inclusive'] else 'brkb'
                expr = f"sv{cutoff}_b_z({a[0]}, {a[1]})"
            elif op == "extract":
                suffix = 'f32' if ins.result.dtype == 'f32' else 's32'
                expr = f"svlastb_{suffix}({a[0]}, {a[1]})"
            elif op == "predicate_to_integer": expr = f"svsel_s32({a[1]}, svdup_n_s32(1), svdup_n_s32(0))"
            elif op == "predicate_bytes": expr = f"svwhilelt_b8((int64_t)0, {a[0]})"
            elif op == 'predicate_halfs': expr = f"svwhilelt_b16((int64_t)0, {a[0]})"
            elif op == 'predicate_words':
                if ins.attrs['element_bits'] not in (8, 16):
                    raise ValueError('packed predicate requires byte or halfword lanes')
                expr = a[0]
            elif op == 'store_f16':
                self.lines.append(f"{pad}svst1_f16({a[0]}, (float16_t *)arg_output_{ins.attrs['output']} + {a[1]}, {a[2]});")
                continue
            elif op == 'splat_f16': expr = f"svdup_n_f16((float16_t){a[0]})"
            elif op == 'broadcast_half':
                expr = f"svcvt_f32_f16_x({a[0]}, svdup_n_f16((float16_t){a[1]}))"
            elif op in {'add_f16', 'sub_f16', 'mul_f16'}:
                expr = f"sv{op}_x({a[0]}, {a[1]}, {a[2]})"
            elif op == 'select_f16': expr = f"svsel_f16({a[0]}, {a[1]}, {a[2]})"
            elif op == 'load_f16':
                load = 'svldnt1_f16' if _streaming_load(ins) else 'svld1_f16'
                base = f"arg_input_{ins.attrs['input']}" if 'input' in ins.attrs else 'workspace'
                expr = f"{load}({a[0]}, (const float16_t *)((const uint8_t *){base} + {a[1]}))"
            elif op == 'load_bf16':
                base = f"arg_input_{ins.attrs['input']}" if 'input' in ins.attrs else 'workspace'
                expr = f"svreinterpret_bf16_u16(svld1_u16({a[0]}, (const uint16_t *)((const uint8_t *){base} + {a[1]})))"
            elif op == 'source_halfs': expr = self.source_halfs(ins, a, depth)
            elif op == 'load_field':
                suffix, ty = ('f32', 'float') if ins.result.dtype == 'vf32' else ('s32', 'int32_t')
                ptr = f"((const {ty} *)arg_input_{ins.attrs['input']} + {a[1]})"
                expr = f"svget2_{suffix}(svld2_{suffix}({a[0]}, {ptr}), {ins.attrs['field']})"
            elif op == 'source_words':
                expr = f"svld1_s32({a[0]}, (const int32_t *)((const uint8_t *)arg_input_{ins.attrs['input']} + {a[1]}))"
            elif op == 'byte_words':
                expr = (f"svreinterpret_s32_s8(svld1_s8({a[0]}, "
                        f"(const int8_t *)arg_input_{ins.attrs['input']} + {a[1]}))")
            elif op == 'word_bytes':
                expr = f"svld4_u8({a[0]}, (const uint8_t *)arg_input_{ins.attrs['input']} + 4 * {a[1]})"
            elif op == 'word_byte':
                expr = f"svreinterpret_s8_u8(svget4_u8({a[0]}, {ins.attrs['byte']}))"
            elif op == 'byte_lsr':
                expr = f"svreinterpret_s8_u8(svlsr_n_u8_x({a[0]}, svreinterpret_u8_s8({a[1]}), {ins.attrs['shift']}))"
            elif op == 'byte_mask':
                expr = f"svreinterpret_s8_u8(svand_n_u8_x({a[0]}, svreinterpret_u8_s8({a[1]}), {ins.attrs['bits']}))"
            elif op == 'byte_splat':
                expr = f"svreinterpret_s8_u8(svdup_n_u8({ins.attrs['bits']}))"
            elif op == 'modular_byte':
                opcode = {'add':'add', 'sub':'sub', 'mul':'mul', 'bit_and':'and',
                          'bit_or':'orr', 'bit_xor':'eor'}[ins.attrs['operation']]
                expr = f"sv{opcode}_s8_x({', '.join(a)})"
            elif op == 'load_partial_word':
                name = ins.result.name
                self.lines.append(f"{pad}int32_t {name} = 0;")
                self.lines.append(f"{pad}__builtin_memcpy(&{name}, (const uint8_t *)"
                                  f"arg_input_{ins.attrs['input']} + {a[0]}, {ins.attrs['bytes']});")
                continue
            elif op == 'byte_dot':
                if ins.attrs['signed']:
                    expr = f"svdot_s32({a[0]}, svreinterpret_s8_s32({a[1]}), svreinterpret_s8_s32({a[2]}))"
                else:
                    expr = (f"svreinterpret_s32_u32(svdot_u32(svreinterpret_u32_s32({a[0]}), "
                            f"svreinterpret_u8_s32({a[1]}), svreinterpret_u8_s32({a[2]})))")
            elif op == 'byte_absdiff':
                suffix = 's8' if ins.attrs['signed'] else 'u8'
                expr = (f"svreinterpret_s32_{suffix}(svabd_{suffix}_z({a[0]}, "
                        f"svreinterpret_{suffix}_s32({a[1]}), svreinterpret_{suffix}_s32({a[2]})))")
            elif op == 'za_read_vertical_i32':
                expr = f"svread_ver_za32_s32_m(svdup_n_s32(0), {a[0]}, {ins.attrs['tile']}, (uint32_t){a[1]})"
            elif op == 'za_read_vertical_f32':
                merge = 'svundef_f32()' if ins.attrs.get('inactive_lanes') == 'unused' else 'svdup_n_f32(0)'
                expr = f"svread_ver_za32_f32_m({merge}, {a[0]}, {ins.attrs['tile']}, (uint32_t){a[1]})"
            elif op == 'zip_bytes':
                half = ins.attrs['half']
                if half not in (0, 1): raise ValueError('zip half must be 0 or 1')
                expr = (f'svreinterpret_s32_u8(svzip{half + 1}_u8('
                        f'svreinterpret_u8_s32({a[0]}), svreinterpret_u8_s32({a[1]})))')
            elif op == 'zip_halfs':
                suffix = {'vbf16': 'bf16', 'vf16': 'f16', 'vi32': 's32'}[ins.result.dtype]
                half = ins.attrs['half']
                if half not in (0, 1): raise ValueError('zip half must be 0 or 1')
                expr = (f'svreinterpret_{suffix}_u16(svzip{half + 1}_u16('
                        f'svreinterpret_u16_{suffix}({a[0]}), svreinterpret_u16_{suffix}({a[1]})))')
            elif op == 'widen_quarter':
                half = 'hi' if ins.attrs['part'] >= 2 else 'lo'
                part = 'hi' if ins.attrs['part'] % 2 else 'lo'
                expr = f"svunpk{part}_s32(svunpk{half}_s16({a[0]}))"
            elif op == "load_i8":
                base = f"arg_input_{ins.attrs['input']}" if 'input' in ins.attrs else 'workspace'
                expr = f"svld1_s8({a[0]}, (const int8_t *){base} + {a[1]})"
            elif op == "za_read_i32":
                merge = 'svundef_s32()' if ins.attrs.get('inactive_lanes') == 'unused' else 'svdup_n_s32(0)'
                expr = f"svread_hor_za32_s32_m({merge}, {a[0]}, {ins.attrs['tile']}, (uint32_t){a[1]})"
            elif op == "i32_to_f32": expr = f"svcvt_f32_s32_x({a[0]}, {a[1]})"
            elif op == 'fexpa':
                if ins.attrs.get('streaming'):
                    # BiSheng 4.2 rejects the ACLE builtin in streaming mode.
                    # Keep the same instruction as the independent LLVM path.
                    self.lines += [f'{pad}svfloat32_t {ins.result.name};',
                        f'{pad}__asm__("fexpa %0.s, %1.s" : "=w"({ins.result.name}) : "w"({a[0]}));']
                    continue
                expr = f'svexpa_f32(svreinterpret_u32_f32({a[0]}))'
            elif op == 'scale': expr = f'svscale_f32_x({", ".join(a)})'
            elif op in {'trig_select', 'trig_square'}:
                name = 'svtssel_f32' if op == 'trig_select' else 'svtsmul_f32'
                expr = f'{name}({a[0]}, svreinterpret_u32_s32({a[1]}))'
            elif op == 'trig_mad': expr = f'svtmad_f32({a[0]}, {a[1]}, {_trig_stage(ins)})'
            elif op == 'reinterpret_i32': expr = f'svreinterpret_s32_f32({a[0]})'
            elif op == 'reinterpret_f32': expr = f'svreinterpret_f32_s32({a[0]})'
            elif op == 'reinterpret_bf16': expr = f'svreinterpret_bf16_s32({a[0]})'
            elif op == 'scalar_half_bits':
                if ins.args[0].dtype == 'bf16':
                    expr = f'(int32_t){a[0]}'
                else:
                    bits = ins.result.name + '_bits'
                    self.lines += [f'{pad}uint16_t {bits};',
                                   f'{pad}__builtin_memcpy(&{bits}, &{a[0]}, 2);']
                    expr = f'(int32_t){bits}'
            elif op == 'half_bits':
                if ins.attrs['storage'] == 'bf16':
                    expr = f'svreinterpret_s32_u32(svlsr_n_u32_x({a[0]}, svreinterpret_u32_f32({a[1]}), 16))'
                else:
                    expr = f'svand_n_s32_x({a[0]}, svreinterpret_s32_f16(svcvt_f16_f32_x({a[0]}, {a[1]})), 65535)'
            elif op == 'integer_and': expr = f'svand_s32_x({", ".join(a)})'
            elif op == 'integer_umul_high':
                expr = (f'svreinterpret_s32_u32(svmulh_u32_x({a[0]}, '
                        f'svreinterpret_u32_s32({a[1]}), svreinterpret_u32_s32({a[2]})))')
            elif op in {'integer_bit_and', 'integer_bit_or', 'integer_bit_xor', 'integer_trunc_div'}:
                opcode = {'integer_bit_and': 'and', 'integer_bit_or': 'orr',
                          'integer_bit_xor': 'eor', 'integer_trunc_div': 'div'}[op]
                expr = f"sv{opcode}_s32_x({', '.join(a)})"
            elif op in {'integer_shift_left', 'integer_shift_right'}:
                opcode = 'lsl' if op == 'integer_shift_left' else 'asr'
                expr = f"sv{opcode}_s32_x({a[0]}, {a[1]}, svreinterpret_u32_s32({a[2]}))"
            elif op == 'integer_uge':
                expr = f'svcmpge_u32({a[0]}, svreinterpret_u32_s32({a[1]}), svreinterpret_u32_s32({a[2]}))'
            elif op == 'shift_right_i32':
                bits = ins.attrs['bits']
                if type(bits) is not int or not 0 <= bits < 32: raise ValueError('INT32 shift range')
                expr = f'svasr_n_s32_x({a[0]}, {a[1]}, {bits})'
            elif op == "cast": expr = self.vector_cast(ins, a)
            elif op == "half_round": expr = self.half_round(*a)
            elif op == "bfloat_round":
                name = 'aks_bfloat_cast_round' if ins.attrs.get('scalar_cast') else 'aks_bfloat_round'
                expr = f"{name}({', '.join(a)})"
            elif op == 'bfloat_encode':
                name = 'aks_bfloat_cast_bits' if ins.attrs.get('scalar_cast', True) else 'aks_bfloat_bits'
                expr = f"{name}({', '.join(a)})"
            elif op == "half_load":
                bf16 = ins.attrs.get('storage') == 'bf16'
                direct = f"(const {'uint16_t' if bf16 else 'float16_t'} *)arg_input_{ins.attrs['input']} + {a[2]}"
                packed = f"(const float *)workspace + {a[1]}"
                if ins.attrs["splat"]:
                    value = f'aks_bf16_decode(*({direct}))' if bf16 else f'(float)*({direct})'
                    expr = f"svdup_n_f32({a[3]} ? {value} : *({packed}))"
                else:
                    raw = f"svld1uh_u32({a[0]}, (const uint16_t *)({direct}))"
                    value = (f"svreinterpret_f32_u32(svlsl_n_u32_x({a[0]}, {raw}, 16))" if bf16
                             else f"svcvt_f32_f16_x({a[0]}, svreinterpret_f16_u32({raw}))")
                    expr = f"({a[3]} ? {value} : svld1_f32({a[0]}, {packed}))"
            elif op == "gather": expr = self.gather(ins, a, depth)
            elif op == "to_predicate": expr = f"svcmpne_n_s32({a[0]}, {a[1]}, 0)"
            elif op in {"logical_and", "logical_or", "logical_xor", "logical_not"}:
                name = {"logical_and": "and", "logical_or": "orr", "logical_xor": "eor", "logical_not": "not"}[op]
                if 'unsigned_interval' in ins.attrs:
                    low, high = ins.attrs['unsigned_interval']
                    if op != 'logical_or' or len(a) != 4 or not 0 <= low < high <= 2**32:
                        raise ValueError('invalid unsigned interval classification')
                    offset = f'svsub_n_u32_x({a[0]}, svreinterpret_u32_s32({a[3]}), UINT32_C({low}))'
                    expr = f'svcmpge_n_u32({a[0]}, {offset}, UINT32_C({high-low}))'
                else:
                    expr = f"sv{name}_b_z({', '.join(a)})"
            elif op == "integer_load":
                ty = {"i8": "int8_t", "u8": "uint8_t", "bool": "uint8_t", "i32": "int32_t"}[ins.attrs["storage"]]
                direct = f"(const {ty} *)arg_input_{ins.attrs['input']} + {a[2]}"
                packed = f"(const int32_t *)workspace + {a[1]}"
                if ins.attrs["splat"]:
                    expr = f"svdup_n_s32({a[3]} ? *({direct}) : *({packed}))"
                else:
                    load = {"i8": "svld1sb_s32", "u8": "svld1ub_s32", "bool": "svld1ub_s32", "i32": "svld1_s32"}[ins.attrs["storage"]]
                    expr = f"({a[3]} ? {load}({a[0]}, {direct}) : svld1_s32({a[0]}, {packed}))"
            elif op == "splat_i32": expr = f"svdup_n_s32({a[0]})"
            elif op == "integer_select": expr = f"svsel_s32({a[1]}, {a[2]}, {a[3]})"
            elif op in {"integer_lt", "integer_gt", "integer_le", "integer_ge", "integer_eq", "integer_ne"}: expr = f"svcmp{op[8:]}_s32({', '.join(a)})"
            elif op in {"integer_add", "integer_sub", "integer_mul"}: expr = f"sv{op[8:]}_s32_x({', '.join(a)})"
            elif op == "workspace_load":
                address = f"(const float *)workspace + {a[1]}"
                if ins.attrs.get("replicate_quad"):
                    expr = f"svld1rq_f32({a[0]}, {address})"
                else:
                    expr = f"svdup_n_f32(*({address}))" if ins.attrs["splat"] else f"svld1_f32({a[0]}, {address})"
            elif op == "workspace_load_i32" and ins.attrs.get("storage") == "i8":
                expr = f"svld1sb_s32({a[0]}, (const int8_t *)workspace + {a[1]})"
            elif op == "workspace_load_i32":
                address = f"(const int32_t *)workspace + {a[1]}"
                expr = f"svdup_n_s32(*({address}))" if ins.attrs["splat"] else f"svld1_s32({a[0]}, {address})"
            elif op == "packed_load":
                packed = f"(const float *)workspace + {a[1]}"
                direct = f"(const float *)arg_input_{ins.attrs['input']} + {a[2]}"
                address = f"({a[3]} ? {direct} : {packed})"
                if len(a) == 5:
                    address = f"({address} + {a[4]})"
                expr = f"svdup_n_f32(*({address}))" if ins.attrs["splat"] else f"svld1_f32({a[0]}, {address})"
            elif op == "splat": expr = f"svdup_n_f32({a[0]})"
            elif op in {'rsqrte', 'rsqrts'}: expr = f"sv{op}_f32({', '.join(a)})"
            elif op == "horizontal_sum": expr = f"svadda_f32({', '.join(a)})"
            elif op == "horizontal_tree_sum": expr = f"svaddv_f32({', '.join(a)})"
            elif op == 'horizontal_sum_i32': expr = f"(int32_t)(uint32_t)svaddv_s32({', '.join(a)})"
            elif op in {"horizontal_max", "horizontal_min"}: expr = f"sv{op[11:]}v_f32({', '.join(a)})"
            elif op in {"horizontal_max_i32", "horizontal_min_i32"}: expr = f"sv{op[11:14]}v_s32({', '.join(a)})"
            elif op in {"maximum", "minimum"}: expr = f"sv{op[:3]}_f32_x({', '.join(a)})"
            elif op == 'product_sub':
                if ins.attrs.get('streaming'):
                    self.lines += [f'{pad}svfloat32_t {ins.result.name} = {a[2]};',
                        f'{pad}__asm__("fnmsb %0.s, %1/m, %2.s, %3.s" : "+w"({ins.result.name}) : "Upl"({a[0]}), "w"({a[3]}), "w"({a[1]}));']
                    continue
                expr = f"svmad_f32_x({a[0]}, {a[2]}, {a[3]}, svneg_f32_x({a[0]}, {a[1]}))"
            elif op == "fma":
                if 'lane' in ins.attrs:
                    expr = f"svmla_lane_f32({a[1]}, {a[3]}, {a[2]}, {ins.attrs['lane']})"
                elif ins.attrs.get('streaming'):
                    self.lines += [f'{pad}svfloat32_t {ins.result.name} = {a[1]};',
                        f'{pad}__asm__("fmla %0.s, %1/m, %2.s, %3.s" : "+w"({ins.result.name}) : "Upl"({a[0]}), "w"({a[2]}), "w"({a[3]}));']
                    continue
                else:
                    expr = f"svmla_f32_m({', '.join(a)})"
            elif op == "za_read":
                merge = 'svundef_f32()' if ins.attrs.get('inactive_lanes') == 'unused' else 'svdup_n_f32(0)'
                expr = f"svread_hor_za32_f32_m({merge}, {a[0]}, {ins.attrs['tile']}, (uint32_t){a[1]})"
            elif op == "select":
                suffix = "b" if ins.result.dtype == "vpred" else "f32"
                expr = f"svsel_{suffix}({a[1]}, {a[2]}, {a[3]})"
            elif op in {"lt", "gt", "le", "ge", "eq", "ne"}: expr = f"svcmp{op}_f32({', '.join(a)})"
            elif op in {'floor', 'ceil', 'trunc', 'round_even'}:
                mode = {'floor': 'm', 'ceil': 'p', 'trunc': 'z', 'round_even': 'n'}[op]
                if ins.attrs.get('streaming'):
                    self.lines += [f'{pad}svfloat32_t {ins.result.name} = {a[1]};',
                        f'{pad}__asm__("frint{mode} %0.s, %1/m, %0.s" : "+w"({ins.result.name}) : "Upl"({a[0]}));']
                    continue
                expr = f"svrint{mode}_f32_x({', '.join(a)})"
            elif op in {"add", "sub", "mul", "div", "sqrt", "abs"}: expr = f"sv{op}_f32_x({', '.join(a)})"
            else: raise NotImplementedError(ins.op)
            ty = {"vpred": "svbool_t", "vpred8": "svbool_t", 'vpred16':'svbool_t', 'vf16':'svfloat16_t', "vf32": "svfloat32_t",
                  "v4bytes": "svuint8x4_t", "vbf16": "svbfloat16_t", "vi8": "svint8_t", "vi32": "svint32_t", "f32": "float", "i32": "int32_t", "i64": "int64_t", "bool": "bool"}[ins.result.dtype]
            self.lines.append(f"{pad}{ty} {ins.result.name} = {expr};")


class ArmLLVMEmitter(LLVMEmitter):
    vf = "<vscale x 4 x float>"
    vp = "<vscale x 4 x i1>"
    vi = "<vscale x 4 x i32>"
    vb = "<vscale x 16 x i8>"
    pb = "<vscale x 16 x i1>"
    vh = '<vscale x 8 x half>'
    vbf = '<vscale x 8 x bfloat>'
    ph = '<vscale x 8 x i1>'
    vnarrow = "<vscale x 4 x i8>"
    vhalf = "<vscale x 4 x half>"

    def source_halfs(self, ins, a):
        pg, position, stride = a
        raw, wide = '<vscale x 8 x i16>', '<vscale x 8 x i64>'
        base = self.pointer('inputs', ins.attrs['input'])
        base = self.temp(f'getelementptr i16, ptr {base}, i64 {position}')
        direct = self.temp(f'icmp eq i64 {stride}, 1')
        contiguous, strided, end = [self.name() for _ in range(3)]
        self.emit_line(f'br i1 {direct}, label %{contiguous}, label %{strided}')
        self.label(contiguous)
        loaded = self.temp(self.intrinsic('llvm.masked.load.nxv8i16.p0', raw,
            ['ptr', 'i32 immarg', self.ph, raw], [base, '2', pg, 'zeroinitializer']))
        self.emit_line(f'br label %{end}')
        self.label(strided)
        lane = self.temp(self.intrinsic('llvm.experimental.stepvector.nxv8i64', wide, [], []))
        first = self.temp(f'insertelement {wide} poison, i64 {stride}, i64 0')
        strides = self.temp(f'shufflevector {wide} {first}, {wide} poison, <vscale x 8 x i32> zeroinitializer')
        offsets = self.temp(f'mul {wide} {lane}, {strides}')
        offsets = self.temp(f'select {self.ph} {pg}, {wide} {offsets}, {wide} zeroinitializer')
        pointers = self.temp(f'getelementptr i16, ptr {base}, {wide} {offsets}')
        gathered = self.temp(self.intrinsic('llvm.masked.gather.nxv8i16.nxv8p0', raw,
            ['<vscale x 8 x ptr>', 'i32 immarg', self.ph, raw], [pointers, '2', pg, 'zeroinitializer']))
        self.emit_line(f'br label %{end}')
        self.label(end)
        value = self.temp(f'phi {raw} [{loaded}, %{contiguous}], [{gathered}, %{strided}]')
        ty = self.vbf if ins.result.dtype == 'vbf16' else self.vh
        return f'bitcast {raw} {value} to {ty}'

    def gather(self, ins, a):
        predicate, index, fallback, stride = a[:4]
        storage = ins.attrs['storage']
        raw_bits = ins.attrs.get('raw_bits', False)
        if raw_bits and (storage not in {'f16', 'bf16'} or ins.result.dtype != 'vi32'):
            raise ValueError('raw half gather requires half storage and integer lanes')
        memory_storage = ins.attrs.get('memory_storage', storage)
        scalar = {'f32': 'float', 'f16': 'half', 'bf16': 'i16', 'i32': 'i32',
                  'i8': 'i8', 'u8': 'i8', 'bool': 'i8'}[memory_storage]
        if raw_bits: scalar = 'i16'
        result_type = self.vf if storage in {'f32', 'f16', 'bf16'} and not raw_bits else self.vi
        indexed_bytes = (scalar == 'i8' and stride == '1'
                         and not any(ins.attrs.get(k) for k in ('affine_view', 'unit_stride', 'non_unit_stride')))
        if not indexed_bytes and not ins.attrs.get('hardware_masked_index'):
            index = self.temp(f"select {self.vp} {predicate}, {self.vi} {index}, {self.vi} zeroinitializer")
        wide = None if indexed_bytes else self.temp(f"sext {self.vi} {index} to <vscale x 4 x i64>")
        if 'table' in ins.attrs:
            base = '@' + ins.attrs['table']
        elif ins.attrs.get('dynamic_workspace'):
            base = self.temp(f"getelementptr i8, ptr %workspace, i64 {a[4]}")
        else:
            base = (self.temp(f"getelementptr i8, ptr %workspace, i64 {ins.attrs['workspace']}")
                    if 'workspace' in ins.attrs else self.pointer('inputs', ins.attrs['input']))
        if ins.attrs.get('affine_view') or ins.attrs.get('input_offset'):
            base = self.temp(f'getelementptr {scalar}, ptr {base}, i64 {a[4]}')
        if not indexed_bytes:
            direct_condition = self.temp(f'icmp eq i64 {stride}, 1')
            direct_label, strided_label, end = [self.name() for _ in range(3)]

        def load_offsets(offsets, contiguous=False, narrow_index=None):
            vector = f"<vscale x 4 x {scalar}>"
            suffix = 'f32' if scalar == 'float' else ('f16' if scalar == 'half' else scalar)
            if contiguous:
                value = self.temp(self.intrinsic(f'llvm.masked.load.nxv4{suffix}.p0', vector,
                    ['ptr', 'i32 immarg', self.vp, vector], [base, '1', predicate, 'zeroinitializer']))
            else:
                if narrow_index is not None:
                    # Preserve proven signed 32-bit element offsets instead of
                    # splitting pointer-vector gathers into 64-bit lane groups.
                    # Unproved wide strides retain the generic gather below.
                    raw_suffix = 'i16' if scalar == 'half' else suffix
                    raw = '<vscale x 4 x i16>' if scalar == 'half' else vector
                    # Byte elements have no scaled-index encoding. LLVM's
                    # scaled byte pseudo cannot be selected by BiSheng.
                    addressing = '' if scalar == 'i8' else '.index'
                    value = self.temp(self.intrinsic(
                        f'llvm.aarch64.sve.ld1.gather.sxtw{addressing}.nxv4{raw_suffix}', raw,
                        [self.vp, 'ptr', self.vi], [predicate, base, narrow_index]))
                    if scalar == 'half':
                        value = self.temp(f'bitcast {raw} {value} to {vector}')
                elif (ins.attrs.get('byte_offsets_i32') and storage in {'f16', 'bf16'}
                        and memory_storage == storage and stride == '1'
                        and not ins.attrs.get('affine_view')):
                    raw = '<vscale x 4 x i16>'
                    value = self.temp(self.intrinsic('llvm.aarch64.sve.ld1.gather.sxtw.index.nxv4i16', raw,
                        [self.vp, 'ptr', self.vi], [predicate, base, index]))
                    if scalar == 'half':
                        value = self.temp(f'bitcast {raw} {value} to {vector}')
                else:
                    if ins.attrs.get('hardware_masked_index'):
                        # Wide pointer-vector gathers still form only valid
                        # inactive addresses. SVE indexed loads form none.
                        offsets = self.temp(f'select {self.vp} {predicate}, <vscale x 4 x i64> {offsets}, <vscale x 4 x i64> zeroinitializer')
                    pointers = self.temp(f"getelementptr {scalar}, ptr {base}, <vscale x 4 x i64> {offsets}")
                    value = self.temp(self.intrinsic(f"llvm.masked.gather.nxv4{suffix}.nxv4p0", vector,
                        ['<vscale x 4 x ptr>', 'i32 immarg', self.vp, vector],
                        [pointers, '1', predicate, 'zeroinitializer']))
            if scalar == 'i8':
                value = self.temp(f"{'sext' if storage == 'i8' else 'zext'} {vector} {value} to {self.vi}")
            elif scalar == 'half':
                # Keep the FP16 conversion boundary explicit. A generic
                # fpext/fptrunc pair can fold into a raw copy and fail to quiet
                # signaling NaNs. Raw payload reads bypass this branch.
                bits = self.temp(f'bitcast {vector} {value} to <vscale x 4 x i16>')
                lanes = self.temp(f'zext <vscale x 4 x i16> {bits} to {self.vi}')
                halves = self.temp(f'bitcast {self.vi} {lanes} to <vscale x 8 x half>')
                value = self.temp(self.intrinsic('llvm.aarch64.sve.fcvt.f32f16', self.vf,
                    [self.vf, self.vp, '<vscale x 8 x half>'],
                    ['zeroinitializer', predicate, halves]))
            elif scalar == 'i16':
                value = self.temp(f'zext {vector} {value} to {self.vi}')
                if not raw_bits:
                    value = self.temp(f'shl {self.vi} {value}, {self.vector_integer_constant(16)}')
                    value = self.temp(f'bitcast {self.vi} {value} to {self.vf}')
            elif scalar == 'float' and storage in {'f16', 'bf16'}:
                value = self.temp(self.half_round(value) if storage == 'f16' else self.bfloat_round(value))
            return value

        if indexed_bytes or ins.attrs.get('unit_stride'):
            if indexed_bytes:
                # Predicated SVE forms an address only for active byte offsets.
                value = load_offsets(None, narrow_index=index)
            else:
                if not (ins.attrs.get('affine_view') or ins.attrs.get('dynamic_workspace')):
                    raise ValueError('unit-stride proof requires an affine view or workspace address')
                value = load_offsets(wide, True)
            if storage == 'bool':
                value = self.temp(f'icmp ne {self.vi} {value}, zeroinitializer')
                result_type = self.vp
            if ins.attrs.get('zero_fallback'):
                return f'select i1 true, {result_type} {value}, {result_type} poison'
            return f'select {self.vp} {predicate}, {result_type} {value}, {result_type} {fallback}'
        branch_condition = 'false' if ins.attrs.get('non_unit_stride') else direct_condition
        self.emit_line(f"br i1 {branch_condition}, label %{direct_label}, label %{strided_label}")
        values = []
        incoming = []
        for label in (direct_label, strided_label):
            self.label(label)
            offsets = wide
            # Scale in 32 bits only when every active displacement fits.
            bounds = (_gather_stride_bounds(ins)
                      if label == strided_label else None)
            if bounds is not None:
                low, high = bounds
                lower = self.temp(f'icmp sge i64 {stride}, {low}')
                upper = self.temp(f'icmp sle i64 {stride}, {high}')
                fits = self.temp(f'and i1 {lower}, {upper}')
                narrow_label, wide_label, merge = [self.name() for _ in range(3)]
                self.emit_line(f'br i1 {fits}, label %{narrow_label}, label %{wide_label}')
                self.label(narrow_label)
                step = self.temp(f'trunc i64 {stride} to i32')
                first = self.temp(f'insertelement {self.vi} poison, i32 {step}, i64 0')
                steps = self.temp(f'shufflevector {self.vi} {first}, {self.vi} poison, {self.vi} zeroinitializer')
                scaled = self.temp(f'mul {self.vi} {index}, {steps}')
                narrowed = self.temp(f'sext {self.vi} {scaled} to <vscale x 4 x i64>')
                narrow_value = load_offsets(narrowed, narrow_index=scaled)
                self.emit_line(f'br label %{merge}')
                self.label(wide_label)
            if label == strided_label:
                first = self.temp(f'insertelement <vscale x 4 x i64> poison, i64 {stride}, i64 0')
                strides = self.temp(f'shufflevector <vscale x 4 x i64> {first}, <vscale x 4 x i64> poison, {self.vi} zeroinitializer')
                offsets = self.temp(f'mul <vscale x 4 x i64> {wide}, {strides}')
            value = load_offsets(offsets, label == direct_label and ins.attrs.get('affine_view', False),
                                 narrow_index=index if label == direct_label else None)
            if bounds is not None:
                self.emit_line(f'br label %{merge}')
                self.label(merge)
                value = self.temp(f'phi {result_type} [{narrow_value}, %{narrow_label}], [{value}, %{wide_label}]')
            values.append(value)
            incoming.append(merge if bounds is not None else label)
            self.emit_line(f"br label %{end}")
        self.label(end)
        value = self.temp(f"phi {result_type} [{values[0]}, %{incoming[0]}], [{values[1]}, %{incoming[1]}]")
        if storage == 'bool':
            value = self.temp(f"icmp ne {self.vi} {value}, zeroinitializer")
            result_type = self.vp
        selected = (f'select i1 true, {result_type} {value}, {result_type} poison'
                    if ins.attrs.get('zero_fallback') else
                    f"select {self.vp} {predicate}, {result_type} {value}, {result_type} {fallback}")
        if storage == 'f16' and not raw_bits:
            # A folded half->float->half conversion must still quiet signaling
            # NaNs like the preceding scalar gather's actual FP conversion.
            value = self.temp(selected)
            bits = self.temp(f'bitcast {self.vf} {value} to {self.vi}')
            magnitude = self.temp(f'and {self.vi} {bits}, {self.vector_integer_constant(0x7fffffff)}')
            nan = self.temp(f'icmp ugt {self.vi} {magnitude}, {self.vector_integer_constant(0x7f800000)}')
            quiet = self.temp(f'or {self.vi} {bits}, {self.vector_integer_constant(0x00400000)}')
            chosen = self.temp(f'select {self.vp} {nan}, {self.vi} {quiet}, {self.vi} {bits}')
            quieted = f'bitcast {self.vi} {chosen} to {self.vf}'
            if ins.attrs.get('affine_view') and not ins.attrs.get('non_unit_stride'):
                quieted = self.temp(quieted)
                return f'select i1 {direct_condition}, {self.vf} {value}, {self.vf} {quieted}'
            return quieted
        return selected

    def vector_cast(self, ins, a):
        predicate, value = a
        source, target = ins.attrs["source"], ins.attrs["target"]
        if target in {"f16", "bf16"}:
            if source not in {"f16", "bf16", "f32"}:
                value = self.temp(f"sitofp {self.vi} {value} to {self.vf}")
            return self.half_round(value) if target == 'f16' else self.bfloat_round(value)
        if source in {"f16", "bf16"}: source = "f32"
        if source == target:
            vector = self.vf if source == "f32" else self.vi
            return f"select {self.vp} {predicate}, {vector} {value}, {vector} {value}"
        if target == "f32": return f"sitofp {self.vi} {value} to {self.vf}"
        if source == "f32":
            mode = ins.attrs["rounding"]
            if mode != "trunc":
                mode = "roundeven" if mode == "nearest_even" else mode
                value = self.temp(self.intrinsic(f"llvm.{mode}.nxv4f32", self.vf, [self.vf], [value]))
            value = self.temp(self.saturating_vector_i32(value))
            if target in {"i8", "u8"}:
                lo, hi = (-128, 127) if target == "i8" else (0, 255)
                low, high = self.vector_integer_constant(lo), self.vector_integer_constant(hi)
                value = self.temp(self.intrinsic("llvm.smax.nxv4i32", self.vi, [self.vi, self.vi], [value, low]))
                return self.intrinsic("llvm.smin.nxv4i32", self.vi, [self.vi, self.vi], [value, high])
            return f"add {self.vi} {value}, zeroinitializer"
        if target in {"i8", "u8"}:
            narrow = self.temp(f"trunc {self.vi} {value} to {self.vnarrow}")
            return f"{'sext' if target == 'i8' else 'zext'} {self.vnarrow} {narrow} to {self.vi}"
        return f"add {self.vi} {value}, zeroinitializer"

    def saturating_vector_i32(self, value):
        # FCVTZS saturates signed overflow and maps NaN to zero. Keep all-lane
        # semantics of the generic LLVM conversion, including inactive lanes.
        predicate = self.temp(self.intrinsic('llvm.aarch64.sve.ptrue.nxv4i1',
                                            self.vp, ['i32 immarg'], ['31']))
        return self.intrinsic('llvm.aarch64.sve.fcvtzs.nxv4i32.nxv4f32', self.vi,
                              [self.vi, self.vp, self.vf], ['zeroinitializer', predicate, value])

    def half_round(self, value):
        narrow = self.temp(f"fptrunc {self.vf} {value} to {self.vhalf}")
        return f"fpext {self.vhalf} {narrow} to {self.vf}"

    def bfloat_round(self, value, predicate=None, *, encoded=False):
        bits = self.temp(f'bitcast {self.vf} {value} to {self.vi}')
        if predicate is None:
            magnitude = self.temp(f'and {self.vi} {bits}, {self.vector_integer_constant(0x7fffffff)}')
            nan = self.temp(f'icmp ugt {self.vi} {magnitude}, {self.vector_integer_constant(0x7f800000)}')
        else:
            # Preserve scalar cast exceptions without observing inactive lanes.
            active = self.temp(f'select {self.vp} {predicate}, {self.vf} {value}, {self.vf} zeroinitializer')
            nan = self.temp(f'fcmp uno {self.vf} {active}, {active}')
        upper = self.temp(f'lshr {self.vi} {bits}, {self.vector_integer_constant(16)}')
        lsb = self.temp(f'and {self.vi} {upper}, {self.vector_integer_constant(1)}')
        rounded = self.temp(f'add {self.vi} {bits}, {self.vector_integer_constant(0x7fff)}')
        rounded = self.temp(f'add {self.vi} {rounded}, {lsb}')
        quiet = self.temp(f'or {self.vi} {bits}, {self.vector_integer_constant(0x00400000)}')
        chosen = self.temp(f'select {self.vp} {nan}, {self.vi} {quiet}, {self.vi} {rounded}')
        if encoded:
            return f'lshr {self.vi} {chosen}, {self.vector_integer_constant(16)}'
        result = self.temp(f'and {self.vi} {chosen}, {self.vector_integer_constant(-65536)}')
        return f'bitcast {self.vi} {result} to {self.vf}'

    def half_load(self, ins, a):
        bf16 = ins.attrs.get('storage') == 'bf16'
        storage, vector_storage, suffix = ('i16', '<vscale x 4 x i16>', 'i16') if bf16 else ('half', self.vhalf, 'f16')
        base = self.pointer("inputs", ins.attrs["input"])
        direct = self.temp(f"getelementptr {storage}, ptr {base}, i64 {a[2]}")
        packed = self.temp(f"getelementptr float, ptr %workspace, i64 {a[1]}")
        direct_label, packed_label, end = [self.name() for _ in range(3)]
        self.emit_line(f"br i1 {a[3]}, label %{direct_label}, label %{packed_label}")
        values = []
        for label, address, scalar, vector, suffix in (
                (direct_label, direct, storage, vector_storage, suffix),
                (packed_label, packed, "float", self.vf, "f32")):
            self.label(label)
            if ins.attrs["splat"]:
                value = self.temp(f"load {scalar}, ptr {address}, align 1")
                if scalar == "half": value = self.temp(f"fpext half {value} to float")
                elif scalar == 'i16':
                    value = self.temp(f'zext i16 {value} to i32')
                    value = self.temp(f'shl i32 {value}, 16')
                    value = self.temp(f'bitcast i32 {value} to float')
                first = self.temp(f"insertelement {self.vf} poison, float {value}, i64 0")
                value = self.temp(f"shufflevector {self.vf} {first}, {self.vf} poison, {self.vi} zeroinitializer")
            else:
                value = self.temp(self.intrinsic(f"llvm.masked.load.nxv4{suffix}.p0", vector,
                    ["ptr", "i32 immarg", self.vp, vector], [address, "1", a[0], "zeroinitializer"]))
                if scalar == "half": value = self.temp(f"fpext {self.vhalf} {value} to {self.vf}")
                elif scalar == 'i16':
                    value = self.temp(f'zext {vector} {value} to {self.vi}')
                    value = self.temp(f'shl {self.vi} {value}, {self.vector_integer_constant(16)}')
                    value = self.temp(f'bitcast {self.vi} {value} to {self.vf}')
            values.append(value)
            self.emit_line(f"br label %{end}")
        self.label(end)
        return f"phi {self.vf} [{values[0]}, %{direct_label}], [{values[1]}, %{packed_label}]"

    def vector_integer_constant(self, value):
        first = self.temp(f"insertelement {self.vi} poison, i32 {value}, i64 0")
        return self.temp(f"shufflevector {self.vi} {first}, {self.vi} poison, {self.vi} zeroinitializer")

    def integer_load(self, ins, a):
        storage = ins.attrs["storage"]
        scalar = "i32" if storage == "i32" else "i8"
        base = self.pointer("inputs", ins.attrs["input"])
        direct = self.temp(f"getelementptr {scalar}, ptr {base}, i64 {a[2]}")
        packed = self.temp(f"getelementptr i32, ptr %workspace, i64 {a[1]}")
        direct_label, packed_label, end = [self.name() for _ in range(3)]
        self.emit_line(f"br i1 {a[3]}, label %{direct_label}, label %{packed_label}")
        values = []
        for label, address, element in ((direct_label, direct, scalar), (packed_label, packed, "i32")):
            self.label(label)
            if ins.attrs["splat"]:
                value = self.temp(f"load {element}, ptr {address}, align 1")
                if element == "i8": value = self.temp(f"{'sext' if storage == 'i8' else 'zext'} i8 {value} to i32")
                value = self.vector_integer_constant(value)
            else:
                vector = self.vi if element == "i32" else self.vnarrow
                value = self.temp(self.intrinsic(f"llvm.masked.load.nxv4{element}.p0", vector,
                    ["ptr", "i32 immarg", self.vp, vector], [address, "1", a[0], "zeroinitializer"]))
                if element == "i8":
                    value = self.temp(f"{'sext' if storage == 'i8' else 'zext'} {vector} {value} to {self.vi}")
            values.append(value)
            self.emit_line(f"br label %{end}")
        self.label(end)
        return f"phi {self.vi} [{values[0]}, %{direct_label}], [{values[1]}, %{packed_label}]"

    def prepare_program(self, program):
        """Keep LLVM phase outlining in the same frontier used by its costs."""
        from .za_export import fold
        program = fold(program)
        original = program
        program = vector_phases.outline(program)
        self._extracted_vector_phases = program is not original
        self.phase_program = program
        program = coalesce_preparation(program)
        if getattr(self, 'outline_reuse', True):
            from .outline_reuse import prepare
            program = prepare(program)
        from .half_conversion import fuse_bfloat_encodings
        return fuse_bfloat_encodings(program)

    def emit(self, program):
        return self.emit_prepared(self.prepare_program(program))

    def emit_prepared(self, program):
        self.counter, self.declarations, self.values = 0, set(), {}
        self.phase_helpers = []
        self._phase_analysis = None
        memory_buffers = self.memory_buffers(program)
        self.interval_predicates = _interval_predicates(program)
        bfloat = program.schedule.bf16_mode == 'sme-standard' and program.sve_bits is None
        signature = "ptr %inputs, ptr %outputs, ptr %strides, ptr %workspace"
        definition = signature.replace("ptr %workspace", "ptr noalias %workspace")
        regions = tile_regions(program)
        self.tile_names = {id(ins): f'aks_sme_tile_{i}' for i, ins in enumerate(regions)}
        streams = stream_regions(program)
        from .outline_reuse import helpers
        self.stream_names, streams = helpers(streams)
        shared_za = any(ins.attrs.get('shared_za') for ins in streams)
        self.lines = exp_notice(program, ';') + log_notice(program, ';') + tanh_notice(program, ';') + trig_notice(program, ';') + [
            f"define i32 @aks_kernel({definition}) {{"]
        self.label("entry")
        self.parameters(program, memory_buffers)
        self.block(program.setup)
        if bfloat:
            saved_fpcr = self.temp('call i64 asm sideeffect "mrs $0, fpcr", "=r,~{memory}"()')
            bf16_fpcr = self.temp(f'and i64 {saved_fpcr}, -8195')
            changed_fpcr = self.temp(f'icmp ne i64 {saved_fpcr}, {bf16_fpcr}')
            set_fpcr, call_body = self.name(), self.name()
            self.emit_line(f'br i1 {changed_fpcr}, label %{set_fpcr}, label %{call_body}')
            self.label(set_fpcr)
            self.emit_line(f'call void asm sideeffect "msr fpcr, $0\\0A\\09isb", "r,~{{memory}}"(i64 {bf16_fpcr})')
            self.emit_line(f'br label %{call_body}')
            self.label(call_body)
        call = self.temp(f"call i32 @aks_sme_body({signature})")
        if bfloat:
            restore_fpcr, finished = self.name(), self.name()
            self.emit_line(f'br i1 {changed_fpcr}, label %{restore_fpcr}, label %{finished}')
            self.label(restore_fpcr)
            self.emit_line(f'call void asm sideeffect "msr fpcr, $0\\0A\\09isb", "r,~{{memory}}"(i64 {saved_fpcr})')
            self.emit_line(f'br label %{finished}')
            self.label(finished)
        self.emit_line(f"ret i32 {call}")
        local = _local_scratch(program)
        body_definition = definition.replace('%workspace','%external_scratch') if local else definition
        self.lines += ["}", f"define internal i32 @aks_sme_body({body_definition}) #90 {{"]
        self.values = {}
        self.label("entry")
        if local:
            self.emit_line(f'%workspace = alloca i8, i64 {local}, align 64')
        self.parameters(program, memory_buffers)
        self.block(program.body)
        self.emit_line("ret i32 0")
        self.lines += ["}", f"define i64 @aks_workspace_size() {{ ret i64 {program.workspace_bytes} }}"]
        for ins in regions:
            args = ''.join(f', i64 %{v.name}' for v in ins.args)
            self.lines.append(f'define internal void @{self.tile_names[id(ins)]}({definition}{args}) #91 {{')
            self.values = {v.name: '%' + v.name for v in ins.args}
            self.label('entry')
            self.parameters(program, memory_buffers)
            self.block(ins.body)
            self.emit_line('ret void')
            self.lines.append('}')
        for ins in streams:
            args = ''.join(f', i64 %{v.name}' for v in ins.args)
            attributes = 94 if ins.attrs.get('shared_za') else 93
            result_type = 'i32' if ins.attrs.get('returns_status') else 'void'
            self.lines.append(f'define internal {result_type} @{self.stream_names[id(ins)]}({definition}{args}) #{attributes} {{')
            self.values = {v.name: '%' + v.name for v in ins.args}
            self.label('entry')
            self.parameters(program, memory_buffers)
            self.fa64_stream = bool(ins.attrs.get('retained_loop'))
            self.block(ins.body)
            self.fa64_stream = False
            self.emit_line('ret i32 0' if ins.attrs.get('returns_status') else 'ret void')
            self.lines.append('}')
        self.lines += sorted(self.declarations)
        ordinary_body = ordinary_driver(program)
        from .region_sme import matrix_features
        features = '+sme,+sve,+sve2' + (',+sme-f64f64' if 'sme-f64f64' in matrix_features(program) else '')
        if 'sme-fa64' in matrix_features(program):
            features += ',+sme-fa64'
        state = ('noinline "aarch64_new_za" ' if shared_za else '' if ordinary_body else
                 '"aarch64_new_za" "aarch64_pstate_sm_body" ')
        self.lines += ['attributes #90 = { ' + ('noinline ' if bfloat else '') + 'nounwind ' + state +
                       f'"target-features"="{features}" }}']
        if streams:
            self.lines += ['attributes #93 = { noinline nounwind "aarch64_new_za" "aarch64_pstate_sm_body" '
                           f'"target-features"="{features}" }}']
        if shared_za:
            shared_features = features if any(s.attrs.get('retained_loop') for s in streams) else '+sme,+sve,+sve2'
            self.lines += ['attributes #94 = { noinline nounwind "aarch64_inout_za" "aarch64_pstate_sm_body" '
                           f'"target-features"="{shared_features}" }}',
                           'attributes #95 = { "aarch64_inout_za" }']
        if regions:
            self.lines += ['attributes #91 = { noinline nounwind "aarch64_inout_za" "aarch64_pstate_sm_enabled" '
                           '"target-features"="+sme,+sve,+sve2" }',
                           'attributes #92 = { "aarch64_inout_za" "aarch64_pstate_sm_enabled" }']
        source = "\n".join(self.lines) + "\n"
        return source + '\n'.join(self.phase_helpers) + ('\n' if self.phase_helpers else '')

    def intrinsic(self, name, result, parameters, args):
        self.declarations.add(f"declare {result} @{name}({', '.join(parameters)})")
        actual = [f"{t.replace(' immarg', '')} {v}" for t, v in zip(parameters, args)]
        return f"call {result} @{name}({', '.join(actual)})"

    def block(self, instructions):
        for ins in instructions:
            if ins.op == 'arm_pow':
                from .sve_pow import emit_llvm
                emit_llvm(self, ins)
                continue
            if ins.op in {'arm_native_bfloat_pair', 'arm_bfloat_sticky_guard'}:
                from .native_bfloat import emit_llvm
                emit_llvm(self, ins)
                continue
            if ins.op in {'arm_column_export_guard', 'arm_fp16_ieee_guard', 'arm_half_stream_guard'}:
                mask = 8194 if ins.op == 'arm_column_export_guard' else 67108864
                if ins.op == 'arm_half_stream_guard':
                    mask |= (3 << 22) | (1 << 19) | 3
                state = self.temp('call i64 asm sideeffect "mrs $0, fpcr", "=r,~{memory}"()')
                masked = self.temp(f'and i64 {state}, {mask}')
                self.values[ins.result.name] = self.temp(f'icmp eq i64 {masked}, 0')
                continue
            if ins.op == 'vector_phase':
                vector_phases.emit_llvm(self, ins)
                continue
            if ins.op == 'arm_stream_prefetch':
                from .stream_prefetch import emit_llvm
                emit_llvm(self, ins)
                continue
            if ins.op.startswith('arm_f64_'):
                from .sve_fp64_codegen import emit_llvm
                emit_llvm(self, ins)
                continue
            if not ins.op.startswith("arm_"):
                super().block([ins])
                continue
            a = [self.values[v.name] for v in ins.args]
            op = ins.op[4:]
            if op in {'stream', 'tile'}:
                args = ''.join(f', i64 {v}' for v in a)
                name = (self.stream_names if op == 'stream' else self.tile_names)[id(ins)]
                guarded_bfloat = ins.attrs.get('bf16_mode') == 'sme-standard'
                if guarded_bfloat:
                    saved = self.temp('call i64 asm sideeffect "mrs $0, fpcr", "=r,~{memory}"()')
                    selected = self.temp(f'and i64 {saved}, -8195')
                    changed = self.temp(f'icmp ne i64 {saved}, {selected}')
                    set_state, call_body, restore_state, finished = (self.name() for _ in range(4))
                    self.emit_line(f'br i1 {changed}, label %{set_state}, label %{call_body}')
                    self.label(set_state)
                    self.emit_line(f'call void asm sideeffect "msr fpcr, $0\\0A\\09isb", "r,~{{memory}}"(i64 {selected})')
                    self.emit_line(f'br label %{call_body}')
                    self.label(call_body)
                attributes = ' #92' if op == 'tile' else ' #95' if ins.attrs.get('shared_za') else ''
                if ins.attrs.get('returns_status'):
                    status = self.temp(f'call i32 @{name}(ptr %inputs, ptr %outputs, ptr %strides, ptr %workspace{args}){attributes}')
                    ok = self.temp(f'icmp eq i32 {status}, 0')
                    success, failure = self.name(), self.name()
                    self.emit_line(f'br i1 {ok}, label %{success}, label %{failure}')
                    self.label(failure)
                    self.emit_line(f'ret i32 {status}')
                    self.label(success)
                    continue
                self.emit_line(f'call void @{name}(ptr %inputs, ptr %outputs, ptr %strides, ptr %workspace{args}){attributes}')
                if guarded_bfloat:
                    self.emit_line(f'br i1 {changed}, label %{restore_state}, label %{finished}')
                    self.label(restore_state)
                    self.emit_line(f'call void asm sideeffect "msr fpcr, $0\\0A\\09isb", "r,~{{memory}}"(i64 {saved})')
                    self.emit_line(f'br label %{finished}')
                    self.label(finished)
                continue
            if op == "za_zero":
                self.emit_line(self.intrinsic("llvm.aarch64.sme.zero", "void", ["i32 immarg"], [str(ins.attrs.get('mask', 255))]))
                continue
            if op in ('za_workspace_load_horizontal', 'za_workspace_store_vertical', 'za_workspace_store_horizontal'):
                address = self.temp(f'getelementptr i32, ptr %workspace, i64 {a[1]}')
                row = self.temp(f'trunc i64 {a[2]} to i32')
                operation = {'za_workspace_load_horizontal': 'ld1w.horiz',
                             'za_workspace_store_vertical': 'st1w.vert',
                             'za_workspace_store_horizontal': 'st1w.horiz'}[op]
                self.emit_line(self.intrinsic('llvm.aarch64.sme.' + operation, 'void',
                    [self.vp, 'ptr', 'i32 immarg', 'i32'], [a[0], address, str(ins.attrs['tile']), row]))
                continue
            if op == 'hint_read':
                base = self.pointer('inputs', ins.attrs['input']) if 'input' in ins.attrs else '%workspace'
                ptr = self.temp(f'getelementptr i8, ptr {base}, i64 {a[0]}')
                self.emit_line(self.intrinsic('llvm.prefetch.p0', 'void',
                    ['ptr', 'i32 immarg', 'i32 immarg', 'i32 immarg'], [ptr, '0', str(ins.attrs['locality']), '1']))
                continue
            if op in ('za_write', 'za_write_i32'):
                suffix, vector = ('i32', self.vi) if op.endswith('i32') else ('f32', self.vf)
                row = self.temp(f'trunc i64 {a[1]} to i32')
                self.emit_line(self.intrinsic('llvm.aarch64.sme.write.horiz.nxv4' + suffix, 'void',
                    ['i32 immarg', 'i32', self.vp, vector], [str(ins.attrs['tile']), row, a[0], a[2]]))
                continue
            if op == "mopa":
                self.emit_line(self.intrinsic("llvm.aarch64.sme.mopa.nxv4f32", "void",
                    ["i32 immarg", self.vp, self.vp, self.vf, self.vf], [str(ins.attrs["tile"]), *a]))
                continue
            if op == "mopa_i8":
                self.emit_line(self.intrinsic("llvm.aarch64.sme.smopa.wide.nxv16i8", "void",
                    ["i32 immarg", self.pb, self.pb, self.vb, self.vb], [str(ins.attrs["tile"]), *a]))
                continue
            if op == 'mopa_f16':
                self.emit_line(self.intrinsic('llvm.aarch64.sme.mopa.wide.nxv8f16','void',
                    ['i32 immarg',self.ph,self.ph,self.vh,self.vh],[str(ins.attrs['tile']),*a]))
                continue
            if op == 'bf16_pair_pipeline':
                from .bf16_pair_pipeline import llvm_inline
                llvm_inline(self,ins)
                continue
            if op == 'mopa_bf16':
                self.emit_line(self.intrinsic('llvm.aarch64.sme.mopa.wide.nxv8bf16', 'void',
                    ['i32 immarg', self.ph, self.ph, self.vbf, self.vbf], [str(ins.attrs['tile']), *a]))
                continue
            if op == "store_i32":
                base = self.pointer("outputs", ins.attrs["output"])
                address = self.temp(f"getelementptr i32, ptr {base}, i64 {a[1]}")
                self.emit_line(self.intrinsic("llvm.masked.store.nxv4i32.p0", "void",
                    [self.vi, "ptr", "i32 immarg", self.vp], [a[2], address, "4", a[0]]))
                continue
            if op == "store_byte":
                base = self.pointer("outputs", ins.attrs["output"])
                address = self.temp(f"getelementptr i8, ptr {base}, i64 {a[1]}")
                value = self.temp(f"trunc {self.vi} {a[2]} to {self.vnarrow}")
                self.emit_line(self.intrinsic("llvm.masked.store.nxv4i8.p0", "void",
                    [self.vnarrow, "ptr", "i32 immarg", self.vp], [value, address, "1", a[0]]))
                continue
            if op == 'store_packed_bytes':
                base = self.pointer("outputs", ins.attrs["output"])
                address = self.temp(f"getelementptr i8, ptr {base}, i64 {a[1]}")
                self.emit_line(self.intrinsic('llvm.masked.store.nxv16i8.p0', 'void',
                                             [self.vb, 'ptr', 'i32 immarg', self.pb], [a[2], address, '1', a[0]]))
                continue
            if op == "store_bool":
                base = self.pointer("outputs", ins.attrs["output"])
                address = self.temp(f"getelementptr i8, ptr {base}, i64 {a[1]}")
                value = self.temp(f"zext {self.vp} {a[2]} to {self.vnarrow}")
                self.emit_line(self.intrinsic("llvm.masked.store.nxv4i8.p0", "void",
                    [self.vnarrow, "ptr", "i32 immarg", self.vp], [value, address, "1", a[0]]))
                continue
            if op == 'store_pair':
                suffix, ty, vec = ('f32', 'float', self.vf) if ins.args[2].dtype == 'vf32' else ('i32', 'i32', self.vi)
                base = self.pointer('outputs', ins.attrs['output'])
                ptr = self.temp(f'getelementptr {ty}, ptr {base}, i64 {a[1]}')
                self.emit_line(self.intrinsic(f'llvm.aarch64.sve.st2.nxv4{suffix}', 'void',
                                              [vec, vec, self.vp, 'ptr'], [a[2], a[3], a[0], ptr]))
                continue
            if op == "store":
                base = self.pointer("outputs", ins.attrs["output"])
                address = self.temp(f"getelementptr float, ptr {base}, i64 {a[1]}")
                self.emit_line(self.intrinsic("llvm.masked.store.nxv4f32.p0", "void",
                    [self.vf, "ptr", "i32 immarg", self.vp], [a[2], address, "4", a[0]]))
                continue
            if op == "store_half":
                base = self.pointer("outputs", ins.attrs["output"])
                address = self.temp(f"getelementptr half, ptr {base}, i64 {a[1]}")
                value = self.temp(f"fptrunc {self.vf} {a[2]} to {self.vhalf}")
                self.emit_line(self.intrinsic("llvm.masked.store.nxv4f16.p0", "void",
                    [self.vhalf, "ptr", "i32 immarg", self.vp], [value, address, "1", a[0]]))
                continue
            if op == "store_bfloat":
                base = self.pointer("outputs", ins.attrs["output"])
                address = self.temp(f'getelementptr i16, ptr {base}, i64 {a[1]}')
                value = self.temp(f'bitcast {self.vf} {a[2]} to {self.vi}')
                value = self.temp(f'lshr {self.vi} {value}, {self.vector_integer_constant(16)}')
                narrow = '<vscale x 4 x i16>'
                value = self.temp(f'trunc {self.vi} {value} to {narrow}')
                self.emit_line(self.intrinsic('llvm.masked.store.nxv4i16.p0', 'void',
                    [narrow, 'ptr', 'i32 immarg', self.vp], [value, address, '1', a[0]]))
                continue
            if op == "workspace_store":
                address = self.temp(f"getelementptr float, ptr %workspace, i64 {a[1]}")
                self.emit_line(self.intrinsic("llvm.masked.store.nxv4f32.p0", "void",
                    [self.vf, "ptr", "i32 immarg", self.vp], [a[2], address, "4", a[0]]))
                continue
            if op == "workspace_store_i32":
                address = self.temp(f"getelementptr i32, ptr %workspace, i64 {a[1]}")
                self.emit_line(self.intrinsic("llvm.masked.store.nxv4i32.p0", "void",
                    [self.vi, "ptr", "i32 immarg", self.vp], [a[2], address, "4", a[0]]))
                continue
            if op == 'workspace_store_half_bits':
                address = self.temp(f'getelementptr i16, ptr %workspace, i64 {a[1]}')
                narrow = '<vscale x 4 x i16>'
                value = self.temp(f'trunc {self.vi} {a[2]} to {narrow}')
                self.emit_line(self.intrinsic('llvm.masked.store.nxv4i16.p0', 'void',
                    [narrow, 'ptr', 'i32 immarg', self.vp], [value, address, '2', a[0]]))
                continue
            if op == "scatter_store" and ins.attrs['storage'] == 'i8':
                base = self.temp(f"getelementptr i8, ptr %workspace, i64 {ins.attrs['workspace']}")
                wide = self.temp(f"sext {self.vi} {a[1]} to <vscale x 4 x i64>")
                pointers = self.temp(f"getelementptr i8, ptr {base}, <vscale x 4 x i64> {wide}")
                value = self.temp(f"trunc {self.vi} {a[2]} to {self.vnarrow}")
                self.emit_line(self.intrinsic("llvm.masked.scatter.nxv4i8.nxv4p0", "void",
                    [self.vnarrow, '<vscale x 4 x ptr>', 'i32 immarg', self.vp], [value, pointers, '1', a[0]]))
                continue
            if op == "scatter_store":
                scalar, vector, suffix = ('float', self.vf, 'f32') if ins.attrs['storage'] == 'f32' else ('i32', self.vi, 'i32')
                base = self.temp(f"getelementptr i8, ptr %workspace, i64 {ins.attrs['workspace']}")
                index = self.temp(f"select {self.vp} {a[0]}, {self.vi} {a[1]}, {self.vi} zeroinitializer")
                wide = self.temp(f"sext {self.vi} {index} to <vscale x 4 x i64>")
                pointers = self.temp(f"getelementptr {scalar}, ptr {base}, <vscale x 4 x i64> {wide}")
                self.emit_line(self.intrinsic(f"llvm.masked.scatter.nxv4{suffix}.nxv4p0", "void",
                    [vector, '<vscale x 4 x ptr>', 'i32 immarg', self.vp], [a[2], pointers, '4', a[0]]))
                continue
            if op == 'output_scatter_store':
                scalar, vector, suffix = ('float', self.vf, 'f32') if ins.attrs['storage'] == 'f32' else ('i32', self.vi, 'i32')
                storage, value, alignment = ins.attrs['storage'], a[3], '4'
                if storage in {'i8', 'u8', 'bool'}:
                    scalar, vector, suffix, alignment = 'i8', self.vnarrow, 'i8', '1'
                    value = (self.temp(f'zext {self.vp} {value} to {vector}') if storage == 'bool'
                             else self.temp(f'trunc {self.vi} {value} to {vector}'))
                elif storage == 'f16':
                    scalar, vector, suffix, alignment = 'half', self.vhalf, 'f16', '1'
                    value = self.temp(f'fptrunc {self.vf} {value} to {vector}')
                elif storage == 'bf16':
                    scalar, vector, suffix, alignment = 'i16', '<vscale x 4 x i16>', 'i16', '1'
                    value = self.temp(self.bfloat_round(value))
                    value = self.temp(f'bitcast {self.vf} {value} to {self.vi}')
                    value = self.temp(f'lshr {self.vi} {value}, {self.vector_integer_constant(16)}')
                    value = self.temp(f'trunc {self.vi} {value} to {vector}')
                base = self.pointer('outputs', ins.attrs['output'])
                base = self.temp(f'getelementptr {scalar}, ptr {base}, i64 {a[1]}')
                index = self.temp(f'select {self.vp} {a[0]}, {self.vi} {a[2]}, {self.vi} zeroinitializer')
                wide = self.temp(f'sext {self.vi} {index} to <vscale x 4 x i64>')
                pointers = self.temp(f'getelementptr {scalar}, ptr {base}, <vscale x 4 x i64> {wide}')
                self.emit_line(self.intrinsic(f'llvm.masked.scatter.nxv4{suffix}.nxv4p0', 'void',
                    [vector, '<vscale x 4 x ptr>', 'i32 immarg', self.vp], [value, pointers, alignment, a[0]]))
                continue
            if op == "predicate" and not ins.attrs.get('proven_full'):
                expr = self.intrinsic("llvm.aarch64.sve.whilelt.nxv4i1.i64", self.vp, ["i64", "i64"], ["0", a[0]])
            elif op in {"predicate", "full_predicate"}:
                expr = f"icmp eq {self.vi} zeroinitializer, zeroinitializer"
            elif op == 'index_i32':
                expr = self.intrinsic('llvm.aarch64.sve.index.nxv4i32', self.vi, ['i32', 'i32'], a)
            elif op == 'table_i32':
                expr = self.intrinsic('llvm.aarch64.sve.tbl.nxv4i32', self.vi, [self.vi, self.vi], a)
            elif op == 'ext_f32':
                expr = self.intrinsic('llvm.aarch64.sve.ext.nxv4f32', self.vf,
                                      [self.vf, self.vf, 'i32 immarg'], [*a, str(ins.attrs['shift'])])
            elif op == 'table2_i32':
                expr = self.intrinsic('llvm.aarch64.sve.tbl2.nxv4i32', self.vi, [self.vi, self.vi, self.vi], a)
            elif op in {'zip_i32', 'unzip_i32'}:
                half = ins.attrs['half']
                if half not in (0, 1): raise ValueError('zip half must be 0 or 1')
                operation = 'zip' if op == 'zip_i32' else 'uzp'
                expr = self.intrinsic(f'llvm.aarch64.sve.{operation}{half + 1}.nxv4i32', self.vi, [self.vi, self.vi], a)
            elif op in {"lane_predicate", "lane_before"}:
                lane = self.temp(f'trunc i64 {a[1]} to i32')
                lanes = self.temp(self.intrinsic('llvm.experimental.stepvector.nxv4i32', self.vi, [], []))
                boundary = self.vector_integer_constant(lane)
                comparison = 'eq' if op == 'lane_predicate' else 'ult'
                selected = self.temp(f'icmp {comparison} {self.vi} {lanes}, {boundary}')
                expr = f'and {self.vp} {a[0]}, {selected}'
            elif op == "any": expr = self.intrinsic('llvm.vector.reduce.or.nxv4i1', 'i1', [self.vp], a)
            elif op == 'count_true':
                expr = self.intrinsic('llvm.aarch64.sve.cntp.nxv4i1', 'i64', [self.vp, self.vp], a)
            elif op in {'masked_mla_i32', 'masked_add_i32'}:
                operation = 'mla' if op == 'masked_mla_i32' else 'add'
                expr = self.intrinsic(f'llvm.aarch64.sve.{operation}.nxv4i32',
                                      self.vi, [self.vp] + [self.vi] * (len(a) - 1), a)
            elif op == 'prefix_until':
                cutoff = 'brka' if ins.attrs['inclusive'] else 'brkb'
                masks = [self.temp(self.intrinsic('llvm.aarch64.sve.convert.to.svbool.nxv4i1',
                              self.pb, [self.vp], [value])) for value in a]
                prefix = self.temp(self.intrinsic(f'llvm.aarch64.sve.{cutoff}.z.nxv16i1',
                                                  self.pb, [self.pb, self.pb], masks))
                expr = self.intrinsic('llvm.aarch64.sve.convert.from.svbool.nxv4i1',
                                      self.vp, [self.pb], [prefix])
            elif op == "extract":
                scalar, vector, suffix = ('float', self.vf, 'f32') if ins.result.dtype == 'f32' else ('i32', self.vi, 'i32')
                expr = self.intrinsic(f'llvm.aarch64.sve.lastb.nxv4{suffix}', scalar, [self.vp, vector], a)
            elif op == "predicate_to_integer": expr = f'zext {self.vp} {a[1]} to {self.vi}'
            elif op == "predicate_bytes":
                expr = self.intrinsic("llvm.aarch64.sve.whilelt.nxv16i1.i64", self.pb, ["i64", "i64"], ["0", a[0]])
            elif op == 'predicate_halfs':
                expr = self.intrinsic('llvm.aarch64.sve.whilelt.nxv8i1.i64',self.ph,['i64','i64'],['0',a[0]])
            elif op == 'predicate_words':
                bits = ins.attrs['element_bits']
                if bits not in (8, 16):
                    raise ValueError('packed predicate requires byte or halfword lanes')
                predicate = a[0]
                if bits == 16:
                    predicate = self.temp(self.intrinsic('llvm.aarch64.sve.convert.to.svbool.nxv8i1',
                                                        self.pb, [self.ph], [predicate]))
                expr = self.intrinsic('llvm.aarch64.sve.convert.from.svbool.nxv4i1',
                                      self.vp, [self.pb], [predicate])
            elif op == 'store_f16':
                base = self.pointer('outputs', ins.attrs['output'])
                address = self.temp(f'getelementptr half, ptr {base}, i64 {a[1]}')
                self.emit_line(self.intrinsic('llvm.masked.store.nxv8f16.p0', 'void',
                    [self.vh, 'ptr', 'i32 immarg', self.ph], [a[2], address, '1', a[0]]))
                continue
            elif op == 'broadcast_half':
                first = self.temp(f'insertelement {self.vh} poison, half {a[1]}, i64 0')
                halves = self.temp(f'shufflevector {self.vh} {first}, {self.vh} poison, <vscale x 8 x i32> zeroinitializer')
                expr = self.intrinsic('llvm.aarch64.sve.fcvt.f32f16', self.vf,
                                      [self.vf, self.vp, self.vh], ['zeroinitializer', a[0], halves])
            elif op == 'splat_f16':
                scalar = self.temp(f'fptrunc float {a[0]} to half')
                first = self.temp(f'insertelement {self.vh} poison, half {scalar}, i64 0')
                expr = f'shufflevector {self.vh} {first}, {self.vh} poison, <vscale x 8 x i32> zeroinitializer'
            elif op in {'add_f16', 'sub_f16', 'mul_f16'}:
                expr = self.intrinsic(f'llvm.aarch64.sve.f{op[:3]}.u.nxv8f16', self.vh,
                                      [self.ph, self.vh, self.vh], a)
            elif op == 'select_f16': expr = f'select {self.ph} {a[0]}, {self.vh} {a[1]}, {self.vh} {a[2]}'
            elif op == 'load_f16':
                base = self.pointer('inputs', ins.attrs['input']) if 'input' in ins.attrs else '%workspace'
                address = self.temp(f"getelementptr i8, ptr {base}, i64 {a[1]}")
                if _streaming_load(ins):
                    expr = self.intrinsic('llvm.aarch64.sve.ldnt1.nxv8f16', self.vh,
                                          [self.ph, 'ptr'], [a[0], address])
                else:
                    expr = self.intrinsic('llvm.masked.load.nxv8f16.p0',self.vh,
                        ['ptr','i32 immarg',self.ph,self.vh],[address,'2',a[0],'zeroinitializer'])
            elif op == 'load_bf16':
                base = self.pointer('inputs', ins.attrs['input']) if 'input' in ins.attrs else '%workspace'
                address = self.temp(f"getelementptr i8, ptr {base}, i64 {a[1]}")
                expr = self.intrinsic('llvm.masked.load.nxv8bf16.p0', self.vbf,
                    ['ptr', 'i32 immarg', self.ph, self.vbf], [address, '2', a[0], 'zeroinitializer'])
            elif op == 'source_halfs': expr = self.source_halfs(ins, a)
            elif op == 'load_field':
                suffix, ty, vec = ('f32', 'float', self.vf) if ins.result.dtype == 'vf32' else ('i32', 'i32', self.vi)
                base = self.pointer('inputs', ins.attrs['input'])
                ptr = self.temp(f'getelementptr {ty}, ptr {base}, i64 {a[1]}')
                pair = f'{{ {vec}, {vec} }}'
                both = self.temp(self.intrinsic(f'llvm.aarch64.sve.ld2.sret.nxv4{suffix}', pair,
                                               [self.vp, 'ptr'], [a[0], ptr]))
                expr = f"extractvalue {pair} {both}, {ins.attrs['field']}"
            elif op == 'source_words':
                base = self.pointer('inputs', ins.attrs['input'])
                address = self.temp(f'getelementptr i8, ptr {base}, i64 {a[1]}')
                expr = self.intrinsic('llvm.masked.load.nxv4i32.p0', self.vi,
                    ['ptr', 'i32 immarg', self.vp, self.vi],
                    [address, str(ins.attrs.get('alignment', 2)), a[0], 'zeroinitializer'])
            elif op == 'byte_words':
                base = self.pointer('inputs', ins.attrs['input'])
                address = self.temp(f'getelementptr i8, ptr {base}, i64 {a[1]}')
                vec = self.temp(self.intrinsic('llvm.masked.load.nxv16i8.p0', self.vb,
                    ['ptr', 'i32 immarg', self.pb, self.vb], [address, '1', a[0], 'zeroinitializer']))
                expr = f'bitcast {self.vb} {vec} to {self.vi}'
            elif op == 'word_bytes':
                base = self.pointer('inputs', ins.attrs['input'])
                ptr = self.temp(f'getelementptr i32, ptr {base}, i64 {a[1]}')
                expr = self.intrinsic('llvm.aarch64.sve.ld4.sret.nxv16i8', LLVM_TYPES['v4bytes'],
                                      [self.pb, 'ptr'], [a[0], ptr])
            elif op == 'word_byte':
                expr = f"extractvalue {LLVM_TYPES['v4bytes']} {a[0]}, {ins.attrs['byte']}"
            elif op in {'byte_mask', 'byte_lsr', 'byte_splat'}:
                imm = ins.attrs['shift' if op == 'byte_lsr' else 'bits']
                first = self.temp(f'insertelement {self.vb} poison, i8 {imm}, i32 0')
                broadcast = f'shufflevector {self.vb} {first}, {self.vb} poison, <vscale x 16 x i32> zeroinitializer'
                if op == 'byte_splat':
                    expr = broadcast
                else:
                    opcode = 'lshr' if op == 'byte_lsr' else 'and'
                    expr = f'{opcode} {self.vb} {a[1]}, {self.temp(broadcast)}'
            elif op == 'modular_byte':
                opcode = {'add':'add', 'sub':'sub', 'mul':'mul', 'bit_and':'and',
                          'bit_or':'or', 'bit_xor':'xor'}[ins.attrs['operation']]
                expr = f'{opcode} {self.vb} {a[1]}, {a[2]}'
            elif op == 'load_partial_word':
                base = self.pointer('inputs', ins.attrs['input'])
                address = self.temp(f'getelementptr i8, ptr {base}, i64 {a[0]}')
                bits = 8 * ins.attrs['bytes']
                load = f'load i{bits}, ptr {address}, align 1'
                expr = load if bits == 32 else f'zext i{bits} {self.temp(load)} to i32'
            elif op == 'byte_dot':
                opcode = 'sdot' if ins.attrs['signed'] else 'udot'
                operands = [self.temp(f'bitcast {self.vi} {v} to {self.vb}') for v in a[1:]]
                expr = self.intrinsic(f'llvm.aarch64.sve.{opcode}.nxv4i32', self.vi,
                                      [self.vi, self.vb, self.vb], [a[0], *operands])
            elif op == 'byte_absdiff':
                opcode = 'sabd' if ins.attrs['signed'] else 'uabd'
                operands = [self.temp(f'bitcast {self.vi} {v} to {self.vb}') for v in a[1:]]
                # Both masked loads zero inactive lanes, as does absdiff(0, 0).
                raw = self.temp(self.intrinsic(f'llvm.aarch64.sve.{opcode}.nxv16i8', self.vb,
                                               [self.pb, self.vb, self.vb], [a[0], *operands]))
                expr = f'bitcast {self.vb} {raw} to {self.vi}'
            elif op == 'za_read_vertical_i32':
                row = self.temp(f'trunc i64 {a[1]} to i32')
                expr = self.intrinsic('llvm.aarch64.sme.read.vert.nxv4i32', self.vi,
                    [self.vi, self.vp, 'i32 immarg', 'i32'], ['zeroinitializer', a[0], str(ins.attrs['tile']), row])
            elif op == 'za_read_vertical_f32':
                row = self.temp(f'trunc i64 {a[1]} to i32')
                merge = 'undef' if ins.attrs.get('inactive_lanes') == 'unused' else 'zeroinitializer'
                expr = self.intrinsic('llvm.aarch64.sme.read.vert.nxv4f32', self.vf,
                    [self.vf, self.vp, 'i32 immarg', 'i32'], [merge, a[0], str(ins.attrs['tile']), row])
            elif op == 'zip_bytes':
                half = ins.attrs['half']
                if half not in (0, 1): raise ValueError('zip half must be 0 or 1')
                left, right = [self.temp(f'bitcast {self.vi} {v} to {self.vb}') for v in a]
                value = self.temp(self.intrinsic(f'llvm.aarch64.sve.zip{half + 1}.nxv16i8',
                                                  self.vb, [self.vb, self.vb], [left, right]))
                expr = f'bitcast {self.vb} {value} to {self.vi}'
            elif op == 'zip_halfs':
                raw = '<vscale x 8 x i16>'
                ty = {'vbf16': self.vbf, 'vf16': self.vh, 'vi32': self.vi}[ins.result.dtype]
                half = ins.attrs['half']
                if half not in (0, 1): raise ValueError('zip half must be 0 or 1')
                left, right = [self.temp(f'bitcast {ty} {v} to {raw}') for v in a]
                value = self.temp(self.intrinsic(f'llvm.aarch64.sve.zip{half + 1}.nxv8i16', raw,
                                                  [raw, raw], [left, right]))
                expr = f'bitcast {raw} {value} to {ty}'
            elif op == 'widen_quarter':
                half = 'hi' if ins.attrs['part'] >= 2 else 'lo'
                part = 'hi' if ins.attrs['part'] % 2 else 'lo'
                ty = '<vscale x 8 x i16>'
                mid = self.temp(self.intrinsic('llvm.aarch64.sve.sunpk' + half + '.nxv8i16', ty,
                                               [self.vb], [a[0]]))
                expr = self.intrinsic('llvm.aarch64.sve.sunpk' + part + '.nxv4i32', self.vi, [ty], [mid])
            elif op == "load_i8":
                base = self.pointer('inputs', ins.attrs['input']) if 'input' in ins.attrs else '%workspace'
                address = self.temp(f"getelementptr i8, ptr {base}, i64 {a[1]}")
                expr = self.intrinsic("llvm.masked.load.nxv16i8.p0", self.vb,
                    ["ptr", "i32 immarg", self.pb, self.vb], [address, "1", a[0], "zeroinitializer"])
            elif op == "za_read_i32":
                row = self.temp(f"trunc i64 {a[1]} to i32")
                merge = 'undef' if ins.attrs.get('inactive_lanes') == 'unused' else 'zeroinitializer'
                expr = self.intrinsic("llvm.aarch64.sme.read.horiz.nxv4i32", self.vi,
                    [self.vi, self.vp, "i32 immarg", "i32"], [merge, a[0], str(ins.attrs["tile"]), row])
            elif op == "i32_to_f32": expr = f"sitofp {self.vi} {a[1]} to {self.vf}"
            elif op == 'fexpa':
                encoding = self.temp(f'bitcast {self.vf} {a[0]} to {self.vi}')
                expr = self.intrinsic('llvm.aarch64.sve.fexpa.x.nxv4f32', self.vf, [self.vi], [encoding])
            elif op == 'scale':
                expr = self.intrinsic('llvm.aarch64.sve.fscale.nxv4f32', self.vf, [self.vp, self.vf, self.vi], a)
            elif op == 'reinterpret_i32': expr = f'bitcast {self.vf} {a[0]} to {self.vi}'
            elif op == 'reinterpret_f32': expr = f'bitcast {self.vi} {a[0]} to {self.vf}'
            elif op == 'reinterpret_bf16': expr = f'bitcast {self.vi} {a[0]} to {self.vbf}'
            elif op == 'scalar_half_bits':
                bits = self.temp(f'bitcast half {a[0]} to i16') if ins.args[0].dtype == 'f16' else a[0]
                expr = f'zext i16 {bits} to i32'
            elif op == 'half_bits':
                if ins.attrs['storage'] == 'bf16':
                    bits = self.temp(f'bitcast {self.vf} {a[1]} to {self.vi}')
                    expr = f'lshr {self.vi} {bits}, {self.vector_integer_constant(16)}'
                else:
                    half = self.temp(f'fptrunc {self.vf} {a[1]} to {self.vhalf}')
                    bits = self.temp(f'bitcast {self.vhalf} {half} to <vscale x 4 x i16>')
                    expr = f'zext <vscale x 4 x i16> {bits} to {self.vi}'
            elif op == 'integer_and': expr = f'and {self.vi} {a[1]}, {a[2]}'
            elif op == 'integer_umul_high':
                expr = self.intrinsic('llvm.aarch64.sve.umulh.nxv4i32', self.vi,
                                      [self.vp, self.vi, self.vi], a)
            elif op in {'integer_bit_and', 'integer_bit_or', 'integer_bit_xor',
                        'integer_shift_left', 'integer_shift_right', 'integer_trunc_div'}:
                opcode = {'integer_bit_and': 'and', 'integer_bit_or': 'or', 'integer_bit_xor': 'xor',
                          'integer_shift_left': 'shl', 'integer_shift_right': 'ashr',
                          'integer_trunc_div': 'sdiv'}[op]
                expr = f"{opcode} {self.vi} {a[1]}, {a[2]}"
            elif op == 'integer_uge':
                compared = self.temp(f'icmp uge {self.vi} {a[1]}, {a[2]}')
                expr = f'and {self.vp} {a[0]}, {compared}'
            elif op == 'shift_right_i32':
                bits = ins.attrs['bits']
                if type(bits) is not int or not 0 <= bits < 32: raise ValueError('INT32 shift range')
                expr = f'ashr {self.vi} {a[1]}, {self.vector_integer_constant(bits)}'
            elif op == "cast": expr = self.vector_cast(ins, a)
            elif op == "half_round": expr = self.half_round(a[1])
            elif op == "bfloat_round":
                expr = self.bfloat_round(a[1], a[0] if ins.attrs.get('scalar_cast') else None)
            elif op == 'bfloat_encode':
                expr = self.bfloat_round(a[1], a[0] if ins.attrs.get('scalar_cast', True) else None,
                                         encoded=True)
            elif op == "half_load": expr = self.half_load(ins, a)
            elif op == "gather": expr = self.gather(ins, a)
            elif op in {'trig_select', 'trig_square'}:
                name = 'ftssel' if op == 'trig_select' else 'ftsmul'
                expr = self.intrinsic(f'llvm.aarch64.sve.{name}.x.nxv4f32', self.vf, [self.vf, self.vi], a)
            elif op == 'trig_mad':
                expr = self.intrinsic('llvm.aarch64.sve.ftmad.x.nxv4f32', self.vf,
                                      [self.vf, self.vf, 'i32 immarg'], [*a, str(_trig_stage(ins))])
            elif op == "to_predicate": expr = f"icmp ne {self.vi} {a[1]}, zeroinitializer"
            elif op in {"logical_and", "logical_or", "logical_xor", "logical_not"} and ins.result.name in self.interval_predicates:
                if op == "logical_not":
                    true = self.temp(f"icmp eq {self.vi} zeroinitializer, zeroinitializer")
                    value = self.temp(f"xor {self.vp} {a[1]}, {true}")
                else:
                    value = self.temp(f"{op[8:]} {self.vp} {a[1]}, {a[2]}")
                expr = f"and {self.vp} {a[0]}, {value}"
            elif op in {"logical_and", "logical_or", "logical_xor", "logical_not"}:
                opcode = {"logical_and": "and", "logical_or": "orr",
                          "logical_xor": "eor", "logical_not": "eor"}[op]
                # Masked XOR with the governing predicate also implements NOT.
                operands = [a[0], a[1], a[0]] if op == "logical_not" else a[:3]
                predicates = [self.temp(self.intrinsic(
                    "llvm.aarch64.sve.convert.to.svbool.nxv4i1",
                    self.pb, [self.vp], [value])) for value in operands]
                result = self.temp(self.intrinsic(
                    f"llvm.aarch64.sve.{opcode}.z.nxv16i1",
                    self.pb, [self.pb] * 3, predicates))
                expr = self.intrinsic("llvm.aarch64.sve.convert.from.svbool.nxv4i1",
                                      self.vp, [self.pb], [result])
            elif op == "integer_load": expr = self.integer_load(ins, a)
            elif op == "splat_i32":
                value = self.vector_integer_constant(a[0])
                expr = f"add {self.vi} {value}, zeroinitializer"
            elif op == "integer_select": expr = f"select {self.vp} {a[1]}, {self.vi} {a[2]}, {self.vi} {a[3]}"
            elif op in {"integer_lt", "integer_gt", "integer_le", "integer_ge", "integer_eq", "integer_ne"}:
                comparison = op[8:] if op in {"integer_eq", "integer_ne"} else 's' + op[8:]
                equal = self.temp(f'icmp {comparison} {self.vi} {a[1]}, {a[2]}')
                expr = f'and {self.vp} {a[0]}, {equal}'
            elif op in {"integer_add", "integer_sub", "integer_mul"}: expr = f"{op[8:]} {self.vi} {a[1]}, {a[2]}"
            elif op == "workspace_load":
                address = self.temp(f"getelementptr float, ptr %workspace, i64 {a[1]}")
                if ins.attrs.get("replicate_quad"):
                    expr = self.intrinsic("llvm.aarch64.sve.ld1rq.nxv4f32", self.vf,
                                          [self.vp, "ptr"], [a[0], address])
                elif ins.attrs["splat"]:
                    value = self.temp(f"load float, ptr {address}, align 4")
                    first = self.temp(f"insertelement {self.vf} poison, float {value}, i64 0")
                    expr = f"shufflevector {self.vf} {first}, {self.vf} poison, {self.vi} zeroinitializer"
                else:
                    expr = self.intrinsic("llvm.masked.load.nxv4f32.p0", self.vf,
                        ["ptr", "i32 immarg", self.vp, self.vf], [address, "4", a[0], "zeroinitializer"])
            elif op == "workspace_load_i32" and ins.attrs.get("storage") == "i8":
                address = self.temp(f"getelementptr i8, ptr %workspace, i64 {a[1]}")
                value = self.temp(self.intrinsic("llvm.masked.load.nxv4i8.p0", self.vnarrow,
                    ["ptr", "i32 immarg", self.vp, self.vnarrow], [address, "1", a[0], "zeroinitializer"]))
                expr = f"sext {self.vnarrow} {value} to {self.vi}"
            elif op == "workspace_load_i32":
                address = self.temp(f"getelementptr i32, ptr %workspace, i64 {a[1]}")
                if ins.attrs['splat']:
                    scalar = self.temp(f'load i32, ptr {address}, align 4')
                    value = self.vector_integer_constant(scalar)
                    expr = f'add {self.vi} {value}, zeroinitializer'
                else:
                    expr = self.intrinsic('llvm.masked.load.nxv4i32.p0', self.vi,
                        ['ptr', 'i32 immarg', self.vp, self.vi], [address, '4', a[0], 'zeroinitializer'])
            elif op == "packed_load":
                packed = self.temp(f"getelementptr float, ptr %workspace, i64 {a[1]}")
                base = self.pointer("inputs", ins.attrs["input"])
                direct = self.temp(f"getelementptr float, ptr {base}, i64 {a[2]}")
                address = self.temp(f"select i1 {a[3]}, ptr {direct}, ptr {packed}")
                if len(a) == 5:
                    address = self.temp(f"getelementptr float, ptr {address}, i64 {a[4]}")
                if ins.attrs["splat"]:
                    value = self.temp(f"load float, ptr {address}, align 4")
                    first = self.temp(f"insertelement {self.vf} poison, float {value}, i64 0")
                    expr = f"shufflevector {self.vf} {first}, {self.vf} poison, {self.vi} zeroinitializer"
                else:
                    expr = self.intrinsic("llvm.masked.load.nxv4f32.p0", self.vf,
                                          ["ptr", "i32 immarg", self.vp, self.vf], [address, "4", a[0], "zeroinitializer"])
            elif op == "splat":
                first = self.temp(f"insertelement {self.vf} poison, float {a[0]}, i64 0")
                expr = f"shufflevector {self.vf} {first}, {self.vf} poison, {self.vi} zeroinitializer"
            elif op in {'rsqrte', 'rsqrts'}:
                expr = self.intrinsic(f"llvm.aarch64.sve.f{op}.x.nxv4f32", self.vf,
                                      [self.vf] * len(a), a)
            elif op == "horizontal_sum":
                expr = self.intrinsic("llvm.aarch64.sve.fadda.nxv4f32", "float", [self.vp, "float", self.vf], a)
            elif op == "horizontal_tree_sum":
                expr = self.intrinsic("llvm.aarch64.sve.faddv.nxv4f32", "float", [self.vp, self.vf], a)
            elif op == 'horizontal_sum_i32':
                total = self.temp(self.intrinsic('llvm.aarch64.sve.saddv.nxv4i32','i64',[self.vp,self.vi],a))
                expr = f'trunc i64 {total} to i32'
            elif op in {"horizontal_max", "horizontal_min"}:
                expr = self.intrinsic(f"llvm.aarch64.sve.f{op[11:]}v.nxv4f32", "float", [self.vp, self.vf], a)
            elif op in {"horizontal_max_i32", "horizontal_min_i32"}:
                expr = self.intrinsic(f"llvm.aarch64.sve.s{op[11:14]}v.nxv4i32", "i32", [self.vp, self.vi], a)
            elif op in {"maximum", "minimum"}:
                expr = self.intrinsic(f"llvm.{op}.nxv4f32", self.vf, [self.vf, self.vf], a[1:])
            elif op == 'product_sub':
                minus = self.temp(f'fneg {self.vf} {a[1]}')
                expr = self.intrinsic('llvm.fma.nxv4f32', self.vf, [self.vf] * 3, [a[2], a[3], minus])
            elif op == "fma":
                if 'lane' in ins.attrs:
                    expr = self.intrinsic("llvm.aarch64.sve.fmla.lane.nxv4f32", self.vf,
                                          [self.vf, self.vf, self.vf, "i32 immarg"],
                                          [a[1], a[3], a[2], str(ins.attrs['lane'])])
                else:
                    expr = self.intrinsic("llvm.aarch64.sve.fmla.nxv4f32", self.vf,
                                          [self.vp, self.vf, self.vf, self.vf], a)
            elif op == "za_read":
                row = self.temp(f"trunc i64 {a[1]} to i32")
                merge = 'undef' if ins.attrs.get('inactive_lanes') == 'unused' else 'zeroinitializer'
                expr = self.intrinsic("llvm.aarch64.sme.read.horiz.nxv4f32", self.vf,
                    [self.vf, self.vp, "i32 immarg", "i32"], [merge, a[0], str(ins.attrs["tile"]), row])
            elif op == "select":
                ty = self.vp if ins.result.dtype == "vpred" else self.vf
                expr = f"select {self.vp} {a[1]}, {ty} {a[2]}, {ty} {a[3]}"
            elif op in {"lt", "gt", "le", "ge", "eq", "ne"}:
                predicate = ('u' if op == 'ne' else 'o') + op
                expr = f"fcmp {predicate} {self.vf} {a[1]}, {a[2]}"
            elif op in {"add", "sub", "mul", "div"}:
                expr = self.intrinsic(f"llvm.aarch64.sve.f{op}.u.nxv4f32", self.vf,
                                      [self.vp, self.vf, self.vf], a)
            elif op in {"sqrt", "abs", 'floor', 'ceil', 'trunc', 'round_even'}:
                name = {'abs': 'fabs', 'round_even': 'roundeven'}.get(op, op)
                expr = self.intrinsic(f"llvm.{name}.nxv4f32", self.vf, [self.vf], [a[1]])
            else: raise NotImplementedError(ins.op)
            self.emit_line(f"%{ins.result.name} = {expr}")
            self.values[ins.result.name] = "%" + ins.result.name


class VectorCEmitter(ArmCEmitter):
    _legacy_pointwise_masks = False

    def extrema_helpers(self, program):
        if not CEmitter.extrema_helpers(self, program):
            return []
        # Scalar reductions should not duplicate values into NEON lanes.
        lines = ['#ifndef __has_builtin', '#define __has_builtin(x) 0', '#endif']
        for suffix, ty, reg in (('f32', 'float', 's'), ('f64', 'double', 'd')):
            for op in ('maximum', 'minimum'):
                lines += [f'static inline {ty} aks_{op}_{suffix}({ty} a, {ty} b) {{',
                          f'#if __has_builtin(__builtin_elementwise_{op})',
                          f'  return __builtin_elementwise_{op}(a, b);', '#else',
                          f'  {ty} result;',
                          f'  __asm__("f{op[:3]} %{reg}0, %{reg}1, %{reg}2" : "=w"(result) : "w"(a), "w"(b));',
                          '  return result;', '#endif', '}']
        return lines

    def prepare_program(self, program):
        if not self._legacy_pointwise_masks and not self._legacy_predicate_extents:
            program = _pointwise_full_predicates(program)
        from .half_conversion import fuse_bfloat_encodings
        return _gather_inactive_values(fuse_bfloat_encodings(program, integer_nan=True))

    def emit(self, program):
        return self.emit_prepared(self.prepare_program(program))

    def emit_prepared(self, program):
        self.repair_lanes = program.sve_bits // 32 if program.sve_bits else None
        self.repair_definitions = []
        self.lines = ['#include <arm_sve.h>', '#include <arm_neon.h>', '#include <stdint.h>',
                      '#include <stdbool.h>', '#include <math.h>'] + self.extrema_helpers(program) + self.cast_helpers(program) + self.bfloat_helpers(program)
        self.lines += exp_notice(program, '//')
        self.lines += log_notice(program, '//')
        self.lines += tanh_notice(program, '//')
        self.lines += trig_notice(program, '//')
        self.lines += pow_helpers(program)
        function_start = len(self.lines)
        self.lines += ['int aks_kernel(void **inputs, void **outputs, const int64_t *strides, void *restrict workspace) {']
        self.parameters(program)
        self.block(program.setup, 1)
        self.block(program.body, 1)
        self.lines += ['  return 0;', '}']
        function_end = len(self.lines)
        from .sve_prefix import lower as lower_prefix, capacity
        prefix = lower_prefix(program)
        if prefix is not None:
            self.lines += ['int aks_kernel_prefix(void **inputs, void **outputs, const int64_t *strides, void *restrict workspace, int64_t aks_count) {',
                           f'  if (aks_count < 0 || aks_count > {capacity(program)}) return -1;',
                           '  if (!aks_count) return 0;']
            self.parameters(prefix)
            self.block(prefix.body, 1)
            self.lines += ['  return 0;', '}',
                           f'int64_t aks_prefix_capacity(void) {{ return {capacity(program)}; }}']
            from .sve_prefix import batch_c
            self.lines.append(batch_c())
        self.lines += [f'uint64_t aks_workspace_size(void) {{ return {program.workspace_bytes}; }}']
        from .vector_module import VectorModule
        self.module = VectorModule('c', tuple(self.lines[:function_start] + self.repair_definitions),
            tuple(self.lines[function_start + 1:function_end]), tuple(self.lines[function_end:]))
        return self.module.render()

    def block(self, instructions, depth):
        from .sve_trig_repair import match_group, emit_c
        lanes = getattr(self, 'repair_lanes', None)
        pending = []
        for ins in instructions:
            matched = match_group(ins, lanes) if lanes is not None else None
            if matched is None:
                pending.append(ins)
            else:
                # Preserve block-wide predicate reuse outside repaired groups.
                if pending:
                    super().block(pending, depth)
                    pending = []
                emit_c(self, ins, matched, lanes, depth)
        if pending:
            super().block(pending, depth)


class VectorLLVMEmitter(ArmLLVMEmitter):
    def prepare_program(self, program):
        from .half_conversion import fuse_bfloat_encodings
        return _gather_inactive_values(fuse_bfloat_encodings(program))

    def emit(self, program):
        return self.emit_prepared(self.prepare_program(program))

    def emit_prepared(self, program):
        self.repair_lanes = program.sve_bits // 32 if program.sve_bits else None
        self.counter, self.declarations, self.values = 0, set(), {}
        self.interval_predicates = _interval_predicates(program)
        self.lines = exp_notice(program, ';') + log_notice(program, ';') + tanh_notice(program, ';') + trig_notice(program, ';') + ['define i32 @aks_kernel(ptr %inputs, ptr %outputs, ptr %strides, ptr noalias %workspace) {']
        function_start = len(self.lines) - 1
        self.label('entry')
        self.parameters(program)
        self.block(program.setup)
        self.block(program.body)
        self.emit_line('ret i32 0')
        self.lines += ['}']
        function_end = len(self.lines)
        from .sve_prefix import lower as lower_prefix, capacity
        prefix = lower_prefix(program)
        if prefix is not None:
            self.counter, self.values = 0, {'aks_count': '%aks_count'}
            self.interval_predicates = _interval_predicates(prefix)
            self.lines += ['define i32 @aks_kernel_prefix(ptr %inputs, ptr %outputs, ptr %strides, ptr noalias %workspace, i64 %aks_count) "target-features"="+sve" {']
            self.label('entry')
            bad = self.temp(f'icmp ugt i64 %aks_count, {capacity(program)}')
            self.emit_line(f'br i1 {bad}, label %invalid, label %valid')
            self.label('invalid')
            self.emit_line('ret i32 -1')
            self.label('valid')
            empty = self.temp('icmp eq i64 %aks_count, 0')
            self.emit_line(f'br i1 {empty}, label %done, label %run')
            self.label('run')
            self.parameters(prefix)
            self.block(prefix.body)
            self.emit_line('br label %done')
            self.label('done')
            self.emit_line('ret i32 0')
            self.lines += ['}', f'define i64 @aks_prefix_capacity() {{ ret i64 {capacity(program)} }}']
            from .sve_prefix import batch_llvm
            self.lines.append(batch_llvm())
        self.lines += [f'define i64 @aks_workspace_size() {{ ret i64 {program.workspace_bytes} }}']
        from .vector_module import VectorModule
        self.module = VectorModule('llvm', tuple(self.lines[:function_start]),
            tuple(self.lines[function_start + 1:function_end]), tuple(self.lines[function_end:]),
            tuple(sorted(self.declarations)))
        self.lines += sorted(self.declarations)
        return self.module.render()

    def block(self, instructions):
        from .sve_trig_repair import match_group, emit_llvm
        lanes = getattr(self, 'repair_lanes', None)
        pending = []
        for ins in instructions:
            matched = match_group(ins, lanes) if lanes is not None else None
            if matched is None:
                pending.append(ins)
            else:
                if pending:
                    super().block(pending)
                    pending = []
                emit_llvm(self, ins, matched, lanes)
        if pending:
            super().block(pending)
