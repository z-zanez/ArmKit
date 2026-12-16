"""Independent source and LLVM textual emitters consuming one loop program."""

import struct
import math


C_TYPES = {"f32": "float", "f64": "double", "i8": "int8_t", "u8": "uint8_t",
           "i32": "int32_t", "i64": "int64_t", "bool": "bool", "v4f32": "float32x4_t",
           "vf32": "svfloat32_t", "vi32": "svint32_t", "v16i8": "int8x16_t"}
LLVM_TYPES = {"f32": "float", "f64": "double", "i8": "i8", "u8": "i8",
              "i32": "i32", "i64": "i64", "bool": "i1", "v4f32": "<4 x float>",
              "vf32": "<vscale x 4 x float>", "vi32": "<vscale x 4 x i32>", "v16i8": "<16 x i8>"}
C_TYPES.update(f16='_Float16', bf16='uint16_t', v8u16='uint16x8_t')
LLVM_TYPES.update(f16='half', bf16='i16', v8u16='<8 x i16>')
C_TYPES.update(vi8='svint8_t', vf16='svfloat16_t', vbf16='svbfloat16_t')
C_TYPES['v4bytes'] = 'svuint8x4_t'
LLVM_TYPES['v4bytes'] = '{ ' + ', '.join(['<vscale x 16 x i8>'] * 4) + ' }'
LLVM_TYPES.update(vi8='<vscale x 16 x i8>', vf16='<vscale x 8 x half>', vbf16='<vscale x 8 x bfloat>')
C_TYPES['v4i32'] = 'int32x4_t'
LLVM_TYPES['v4i32'] = '<4 x i32>'
C_TYPES['vi64'] = 'svint64_t'
LLVM_TYPES['vi64'] = '<vscale x 2 x i64>'
C_TYPES['vpred'] = 'svbool_t'
LLVM_TYPES['vpred'] = '<vscale x 4 x i1>'
C_TYPES.update(vf64='svfloat64_t', vpred64='svbool_t')
LLVM_TYPES.update(vf64='<vscale x 2 x double>', vpred64='<vscale x 2 x i1>')
C_TYPES['v2f64'] = 'double __attribute__((vector_size(16)))'
LLVM_TYPES['v2f64'] = '<2 x double>'


class CEmitter:
    def bfloat_helpers(self, program):
        if not any(n.dtype.value == 'bf16' for n in program.kernel.semantic_nodes): return []
        return ['static inline float aks_bf16_decode(uint16_t input) {',
                '  uint32_t bits = (uint32_t)input << 16; float value;',
                '  __builtin_memcpy(&value, &bits, 4); return value;', '}',
                'static inline uint16_t aks_bf16_encode(double input) {',
                '  float value = (float)input; uint32_t bits;',
                '  __builtin_memcpy(&bits, &value, 4);',
                '  if (isnan(input)) return (uint16_t)((bits >> 16) | 0x40);',
                '  if ((double)value != input) {',
                '    if (fabs((double)value) > fabs(input)) --bits;',
                '    bits |= 1;', '  }',
                '  return (uint16_t)((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);', '}']

    def literal(self, value):
        if type(value) is bool: return "true" if value else "false"
        if isinstance(value, float) and math.isnan(value): return "NAN"
        if isinstance(value, float) and math.isinf(value): return "INFINITY" if value > 0 else "-INFINITY"
        return repr(value)

    def extrema_helpers(self, program):
        if not any(node.dtype.floating and (node.op in {"max", "min"} or
                   (node.op == "scatter" and node.attr("reduction") in {"max", "min"}))
                   for node in program.kernel.semantic_nodes): return []
        lines = []
        for suffix, ty in (("f32", "float"), ("f64", "double")):
            for op, compare, sign in (("maximum", ">", "&&"), ("minimum", "<", "||")):
                lines += [f'static inline {ty} aks_{op}_{suffix}({ty} a, {ty} b) {{',
                          '  if (isnan(a) || isnan(b)) return NAN;',
                          f'  if (a == 0 && b == 0) return (signbit(a) {sign} signbit(b)) ? -0.0 : 0.0;',
                          f'  return a {compare} b ? a : b;', '}']
        return lines

    def cast_helpers(self, program):
        if not any(node.op == "cast" and dict(node.attrs).get("saturate") for node in program.kernel.semantic_nodes):
            return []
        return ['static double aks_sat_integer(double x, double lo, double hi, int mode) {',
                '  if (isnan(x)) return 0;', '  if (x <= lo) return lo;', '  if (x >= hi) return hi;',
                '  if (mode == 1) return trunc(x);', '  if (mode == 2) return floor(x);',
                '  if (mode == 3) return ceil(x);',
                '  double lower = floor(x), fraction = x - lower;',
                '  return lower + (fraction > 0.5 || (fraction == 0.5 && fmod(lower, 2.0) != 0.0));', '}']

    def parameters(self, program):
        from .constants import tables
        for name,dtype,values in tables(program):
            storage = C_TYPES[dtype]
            if dtype == 'f16':
                values = tuple(struct.unpack('<H', struct.pack('<e', value))[0] for value in values)
                storage = 'uint16_t'
            if dtype == 'bf16':
                from .bfloat16 import scalar_bits
                values = tuple(scalar_bits(value) for value in values)
            initializer = ', '.join(self.literal(value) for value in (values or (0,)))
            self.lines.append(f'  static const {storage} {name}[{max(1,len(values))}] = {{{initializer}}};')
        from .atomic_memory import BufferRef, validate_program
        from .reference_memory import validate_program as validate_references
        self.atomic_buffers = validate_program(program)
        self.reference_buffers = validate_references(program)
        from .indirect_streams import plan as plan_read_ahead
        self.read_ahead = plan_read_ahead(program, self.reference_buffers)
        for index, _ in enumerate(program.kernel.inputs):
            access = (self.atomic_buffers.get(BufferRef('input', index)) or
                      self.reference_buffers.get(BufferRef('input', index)))
            qualifier = '' if access and access.writes else 'const '
            self.lines.append(f"  {qualifier}void *arg_input_{index} = inputs[{index}];")
        from .internal_inputs import descriptors
        for index, _ in enumerate(descriptors(program), start=len(program.kernel.inputs)):
            self.lines.append(f"  const void *arg_input_{index} = inputs[{index}];")
        for index, _ in enumerate(program.kernel.outputs):
            self.lines.append(f"  void *arg_output_{index} = outputs[{index}];")
        for index in range(program.stride_count):
            self.lines.append(f"  const int64_t arg_stride_{index} = strides[{index}];")

    def emit(self, program):
        self.lines = ["#include <stdint.h>", "#include <stdbool.h>", "#include <math.h>"]
        self.lines += self.cast_helpers(program)
        self.lines += self.extrema_helpers(program)
        self.lines += self.bfloat_helpers(program)
        self.lines += ["int aks_kernel(void **inputs, void **outputs, const int64_t *strides, void *restrict workspace) {"]
        self.parameters(program)
        self.block(program.body, 1)
        self.lines += ["  return 0;", "}", f"uint64_t aks_workspace_size(void) {{ return {program.workspace_bytes}; }}"]
        return "\n".join(self.lines) + "\n"

    def block(self, instructions, depth):
        pad = "  " * depth
        for ins in instructions:
            if ins.op.startswith('fold_'):
                from .range_fold_codegen import emit_c
                emit_c(self, ins, depth)
                continue
            if ins.op.startswith('pair64_'):
                from .paired_states import c_line
                self.lines.append(pad + c_line(ins))
                continue
            if ins.op.startswith('reference_'):
                from .reference_codegen import emit_c
                emit_c(self, ins, depth)
                if hint := self.read_ahead.get(id(ins)):
                    from .indirect_streams import emit_c as read_ahead
                    read_ahead(self, hint, depth)
                continue
            if ins.op.startswith('atomic_'):
                from .atomic_codegen import emit_c
                emit_c(self, ins, depth)
                continue
            if ins.op == 'check':
                self.lines.append(f'{pad}if (!{ins.args[0].name}) return {ins.attrs["status"]};')
                continue
            if ins.op == 'while':
                split = ins.attrs['condition_count']
                phase = ins.attrs.get('phase')
                if phase is not None: self.lines.append(f'{pad}bool {phase.name} = false;')
                self.lines.append(pad + 'while (true) {')
                self.block(ins.body[:split], depth + 1)
                self.lines.append(f'{pad}  if (!{ins.args[0].name}) break;')
                self.block(ins.body[split:], depth + 1)
                if phase is not None: self.lines.append(f'{pad}  {phase.name} = !{phase.name};')
                self.lines.append(pad + '}')
                continue
            if ins.op in {"for", "reduce", "reduce_group"}:
                iv = ins.attrs["iv"].name
                accs = (ins.attrs["acc"],) if ins.op == "reduce" else ins.attrs.get("accs", ())
                results = (ins.result,) if ins.op == "reduce" else ins.attrs.get("results", ())
                initials = ins.attrs.get('initials', (ins.attrs.get('initial', 0),) * len(accs))
                for acc, initial in zip(accs, initials):
                    if hasattr(initial, "name"): initial = initial.name
                    elif acc.dtype == "vf32": initial = f"svdup_n_f32({self.literal(initial)})"
                    elif acc.dtype == 'vf64': initial = f'svdup_n_f64({self.literal(initial)})'
                    elif acc.dtype == 'bf16':
                        from .bfloat16 import scalar_bits
                        initial = str(scalar_bits(initial))
                    else: initial = self.literal(initial)
                    self.lines.append(f"{pad}{C_TYPES[acc.dtype]} {acc.name} = {initial};")
                bound = ins.attrs["extent"]
                bound = bound.name if hasattr(bound, "name") else bound
                if ins.attrs.get('unroll') is False:
                    self.lines += [pad + '#if defined(__clang__)', pad + '#pragma clang loop unroll(disable)',
                                   pad + '#elif defined(__GNUC__)', pad + '#pragma GCC unroll 1', pad + '#endif']
                elif 'unroll_count' in ins.attrs:
                    count = ins.attrs['unroll_count']
                    self.lines += [pad + '#if defined(__clang__)', pad + f'#pragma clang loop unroll_count({count})',
                                   pad + '#elif defined(__GNUC__)', pad + f'#pragma GCC unroll {count}', pad + '#endif']
                self.lines.append(f"{pad}for (int64_t {iv} = 0; {iv} < {bound}; ++{iv}) {{")
                self.block(ins.body, depth + 1)
                for acc, update in zip(accs, ins.args):
                    self.lines.append(f"{pad}  {acc.name} = {update.name};")
                if ins.attrs.get('stop_after_update'):
                    self.lines.append(f"{pad}  if ({ins.args[-1].name}) break;")
                self.lines.append(pad + "}")
                for acc, result in zip(accs, results):
                    self.lines.append(f"{pad}{C_TYPES[result.dtype]} {result.name} = {acc.name};")
                continue
            if ins.op == "if":
                self.lines.append(f"{pad}if ({ins.args[0].name}) {{")
                self.block(ins.body, depth + 1)
                self.lines.append(pad + "}")
                continue
            if ins.op == "if_value":
                condition, yes, no = (v.name for v in ins.args)
                self.lines.append(f"{pad}{C_TYPES[ins.result.dtype]} {ins.result.name} = {no};")
                self.lines.append(f"{pad}if ({condition}) {{")
                self.block(ins.body, depth + 1)
                self.lines.append(f"{pad}  {ins.result.name} = {yes};")
                self.lines.append(pad + "}")
                continue
            if ins.op == "if_values":
                results = ins.attrs['results']
                count, split = len(results), ins.attrs['then_count']
                for result in results:
                    self.lines.append(f'{pad}{C_TYPES[result.dtype]} {result.name};')
                self.lines.append(f'{pad}if ({ins.args[0].name}) {{')
                self.block(ins.body[:split], depth + 1)
                for result, value in zip(results, ins.args[1:1 + count]):
                    self.lines.append(f'{pad}  {result.name} = {value.name};')
                self.lines.append(pad + '} else {')
                self.block(ins.body[split:], depth + 1)
                for result, value in zip(results, ins.args[1 + count:]):
                    self.lines.append(f'{pad}  {result.name} = {value.name};')
                self.lines.append(pad + '}')
                continue
            args = [v.name for v in ins.args]
            if ins.op == "workspace_store":
                self.lines.append(f"{pad}__builtin_memcpy((uint8_t *)workspace + {args[0]}, &{args[1]}, sizeof({args[1]}));")
                continue
            if ins.op == "workspace_load":
                self.lines.append(f"{pad}{C_TYPES[ins.result.dtype]} {ins.result.name};")
                self.lines.append(f"{pad}__builtin_memcpy(&{ins.result.name}, (const uint8_t *)workspace + {args[0]}, sizeof({ins.result.name}));")
                continue
            if ins.op == "pack_copy4bytes":
                self.lines.append(f"{pad}__builtin_memcpy((int8_t *)workspace + {args[0]}, "
                                  f"(const int8_t *)arg_input_{ins.attrs['input']} + {args[1]}, 4);")
                continue
            if ins.op == "pack_store16bytes":
                self.lines.append(f"{pad}vst1q_s8((int8_t *)workspace + {args[0]}, {args[1]});")
                continue
            if ins.op == "pack_store8halfs":
                self.lines.append(f"{pad}vst1q_u16((uint16_t *)((uint8_t *)workspace + {args[0]}), {args[1]});")
                continue
            if ins.op == "pack_store":
                packed_type = C_TYPES[ins.args[1].dtype]
                self.lines.append(f"{pad}(({packed_type} *)workspace)[{args[0]}] = {args[1]};")
                continue
            if ins.op in {"pack_store4", "store4"}:
                integer = ins.args[1].dtype == 'v4i32'
                scalar, suffix = ('int32_t', 's32') if integer else ('float', 'f32')
                base = 'workspace' if ins.op == 'pack_store4' else f"arg_output_{ins.attrs['output']}"
                self.lines.append(f"{pad}vst1q_{suffix}(({scalar} *){base} + {args[0]}, {args[1]});")
                continue
            if ins.op == "store":
                self.lines.append(f"{pad}(({C_TYPES[ins.args[1].dtype]} *)arg_output_{ins.attrs['output']})[{args[0]}] = {args[1]};")
                continue
            ty = C_TYPES[ins.result.dtype]
            if ins.op == "constant":
                value = ins.attrs["value"]
                if ins.result.dtype == 'bf16':
                    from .bfloat16 import scalar_bits
                    expr = str(scalar_bits(value))
                else: expr = self.literal(value)
            elif ins.op == 'bf16_encode': expr = f'aks_bf16_encode({args[0]})'
            elif ins.op == 'bf16_decode': expr = f'aks_bf16_decode({args[0]})'
            elif ins.op == "pack_load4":
                storage = ins.attrs.get('storage', 'f32')
                scalar = 'uint8_t' if storage == 'bool' else C_TYPES[storage]
                source = f"(const {scalar} *)arg_input_{ins.attrs['input']} + {args[0]}"
                if storage == 'bool':
                    raw = ins.result.name + '_bytes'
                    self.lines += [f'{pad}uint8x8_t {raw} = vdup_n_u8(0);',
                                   f'{pad}__builtin_memcpy(&{raw}, {source}, 4);']
                    expr = f'vmovl_u16(vget_low_u16(vmovl_u8({raw})))'
                    expr = f'vandq_u32(vcgtq_u32({expr}, vdupq_n_u32(0)), vdupq_n_u32(1))'
                    expr = f'vreinterpretq_s32_u32({expr})'
                elif storage == 'bf16':
                    expr = f'vreinterpretq_f32_u32(vshll_n_u16(vld1_u16({source}), 16))'
                else:
                    expr = f'vld1q_{"s32" if storage == "i32" else "f32"}({source})'
            elif ins.op == "pack_load16bytes":
                expr = f"vld1q_s8((const int8_t *)arg_input_{ins.attrs['input']} + {args[0]})"
            elif ins.op == "pack_load8halfs":
                expr = f"vld1q_u16((const uint16_t *)arg_input_{ins.attrs['input']} + {args[0]})"
            elif ins.op in {"shuffle4", "shuffle16bytes", "shuffle8halfs"}:
                expr = f"__builtin_shufflevector({args[0]}, {args[1]}, {', '.join(map(str, ins.attrs['mask']))})"
            elif ins.op == "stride": expr = f"arg_stride_{ins.attrs['slot']}"
            elif ins.op == 'table_load':
                expr = f"{ins.attrs['table']}[{args[0]}]"
                if ins.result.dtype == 'f16':
                    # One compact representation serves both scalar and SVE reads.
                    self.lines += [f'{pad}{ty} {ins.result.name};',
                                   f'{pad}__builtin_memcpy(&{ins.result.name}, &{expr}, sizeof({ty}));']
                    continue
            elif ins.op == "load":
                storage = "uint8_t" if ins.result.dtype == "bool" else ty
                expr = f"((const {storage} *)arg_input_{ins.attrs['input']})[{args[0]}]"
                if ins.result.dtype == "bool": expr += " != 0"
            elif ins.op == 'bitcast':
                self.lines += [f'{pad}{ty} {ins.result.name};',
                               f'{pad}__builtin_memcpy(&{ins.result.name}, &{args[0]}, sizeof({ty}));']
                continue
            elif ins.op == "cast":
                if ins.attrs.get("saturate"):
                    lo, hi = {"i8": (-128, 127), "u8": (0, 255), "i32": (-2147483648, 2147483647)}[ins.result.dtype]
                    mode = {"nearest_even": 0, "trunc": 1, "floor": 2, "ceil": 3}[ins.attrs["rounding"]]
                    expr = f"({ty})aks_sat_integer((double){args[0]}, {lo}.0, {hi}.0, {mode})"
                else:
                    expr = f"({ty}){args[0]}"
            elif ins.op == 'fma':
                function = '__builtin_fmaf' if ins.result.dtype == 'f32' else '__builtin_fma'
                expr = f"{function}({', '.join(args)})"
            elif ins.op == "select": expr = f"{args[0]} ? {args[1]} : {args[2]}"
            elif ins.op == "logical_not": expr = f"!{args[0]}"
            elif ins.op in {'bit_and', 'bit_or', 'bit_xor'}:
                symbol = {'bit_and': '&', 'bit_or': '|', 'bit_xor': '^'}[ins.op]
                expr = f"{args[0]} {symbol} {args[1]}"
            elif ins.op == 'shift_left': expr = f"(int32_t)((uint32_t){args[0]} << {args[1]})"
            elif ins.op == 'shift_right':
                expr = (f"(int32_t)(((uint32_t){args[0]} >> {args[1]}) | "
                        f"({args[0]} < 0 ? ~(UINT32_MAX >> {args[1]}) : 0))")
            elif ins.op == 'trunc_div': expr = f"{args[0]} / {args[1]}"
            elif ins.op in {"logical_and", "logical_or", "logical_xor"}:
                symbol = {"logical_and": "&", "logical_or": "|", "logical_xor": "^"}[ins.op]
                expr = f"{args[0]} {symbol} {args[1]}"
            elif ins.op in {"maximum", "minimum"}:
                if ins.result.dtype.startswith("f"):
                    expr = f"aks_{ins.op}_{ins.result.dtype}({', '.join(args)})"
                else:
                    compare = ">" if ins.op == "maximum" else "<"
                    expr = f"({args[0]} {compare} {args[1]}) ? {args[0]} : {args[1]}"
            elif ins.op in {'floor', 'ceil', 'trunc', 'round_even'}:
                suffix = 'f' if ins.result.dtype == 'f32' else ''
                name = 'roundeven' if ins.op == 'round_even' else ins.op
                expr = f"__builtin_{name}{suffix}({args[0]})"
            elif ins.op == 'pow':
                suffix = 'f' if ins.result.dtype == 'f32' else ''
                expr = f"pow{suffix}({args[0]}, {args[1]})"
            elif ins.op in {"exp", "log", "sqrt", "tanh", "sin", "cos", "abs"}:
                suffix = "f" if ins.result.dtype == "f32" else ""
                function = "fabs" if ins.op == "abs" else ins.op
                expr = f"{function}{suffix}({args[0]})"
            else:
                symbol = {"add": "+", "sub": "-", "mul": "*", "div": "/", "idiv": "/",
                          "rem": "%", "lt": "<", "gt": ">", "le": "<=", "ge": ">=",
                          "eq": "==", "ne": "!=", "and": "&"}[ins.op]
                if ins.result.dtype in {"i8", "u8", "i32"} and ins.op in {"add", "sub", "mul"}:
                    # Unsigned arithmetic gives defined modulo semantics, not signed C overflow.
                    expr = f"({ty})((uint32_t){args[0]} {symbol} (uint32_t){args[1]})"
                else: expr = f"{args[0]} {symbol} {args[1]}"
            self.lines.append(f"{pad}{ty} {ins.result.name} = {expr};")


class LLVMEmitter:
    def __init__(self):
        self.counter = 0
        self.declarations = set()

    def name(self):
        self.counter += 1
        return f"t{self.counter}"

    def emit_line(self, line):
        self.lines.append("  " + line)

    def label(self, name):
        self.current = name
        self.lines.append(name + ":")

    def temp(self, operation):
        name = self.name()
        self.emit_line(f"%{name} = {operation}")
        return "%" + name

    def literal(self, value, dtype):
        if dtype in {'vf32', 'vf64'} and value == 0: return "zeroinitializer"
        if dtype == "bool": return "true" if value else "false"
        if dtype == 'f16': return '0xH' + struct.pack('>e', float(value)).hex().upper()
        if dtype == 'bf16':
            from .bfloat16 import scalar_bits
            return str(scalar_bits(value))
        if dtype in {"f32", "f64"}:
            if dtype == "f32": value = struct.unpack("f", struct.pack("f", value))[0]
            bits = struct.unpack(">Q", struct.pack(">d", float(value)))[0]
            return f"0x{bits:016X}"
        return str(value)

    def typed(self, value):
        return LLVM_TYPES[value.dtype] + " " + self.values[value.name]

    @staticmethod
    def memory_buffers(program):
        from .atomic_memory import validate_program
        from .reference_memory import validate_program as validate_references
        return validate_program(program), validate_references(program)

    def parameters(self, program, memory_buffers=None):
        from .constants import tables
        for name,dtype,values in tables(program):
            ty = LLVM_TYPES[dtype]
            initializer = ', '.join(ty+' '+self.literal(value,dtype) for value in (values or (0,)))
            self.declarations.add(f'@{name} = private constant [{max(1,len(values))} x {ty}] [{initializer}]')
        if memory_buffers is None:
            memory_buffers = self.memory_buffers(program)
        self.atomic_buffers, self.reference_buffers = memory_buffers
        from .indirect_streams import plan as plan_read_ahead
        self.read_ahead = plan_read_ahead(program, self.reference_buffers)
        self.pointer_values = {}
        for collection, nodes in (("inputs", program.kernel.inputs), ("outputs", program.kernel.outputs)):
            for index, _ in enumerate(nodes):
                self.pointer_values[(collection, index)] = self.pointer(collection, index)
        from .internal_inputs import descriptors
        for index, _ in enumerate(descriptors(program), start=len(program.kernel.inputs)):
            self.pointer_values[('inputs', index)] = self.pointer('inputs', index)
        self.stride_values = {}
        for index in range(program.stride_count):
            address = self.temp(f"getelementptr i64, ptr %strides, i64 {index}")
            self.stride_values[index] = self.temp(f"load i64, ptr {address}, align 8")

    def emit(self, program):
        self.counter, self.declarations, self.values = 0, set(), {}
        self.lines = ["define i32 @aks_kernel(ptr %inputs, ptr %outputs, ptr %strides, ptr noalias %workspace) {"]
        self.label("entry")
        self.parameters(program)
        self.block(program.body)
        self.emit_line("ret i32 0")
        self.lines += ["}", f"define i64 @aks_workspace_size() {{ ret i64 {program.workspace_bytes} }}"] + sorted(self.declarations)
        return "\n".join(self.lines) + "\n"

    def loop(self, ins):
        header, body, latch, end = [self.name() for _ in range(4)]
        preheader = self.current
        iv = ins.attrs["iv"]
        self.values[iv.name] = "%" + iv.name
        next_iv = self.name()
        self.emit_line(f"br label %{header}")
        self.label(header)
        self.emit_line(f"%{iv.name} = phi i64 [0, %{preheader}], [%{next_iv}, %{latch}]")
        accs = (ins.attrs["acc"],) if ins.op == "reduce" else ins.attrs.get("accs", ())
        results = (ins.result,) if ins.op == "reduce" else ins.attrs.get("results", ())
        initials = ins.attrs.get('initials', (ins.attrs.get('initial', 0),) * len(accs))
        backedges = []
        for acc, update_value, initial in zip(accs, ins.args, initials):
            self.values[acc.name] = "%" + acc.name
            ty = LLVM_TYPES[acc.dtype]
            update = "%" + update_value.name
            initial = self.values[initial.name] if hasattr(initial, "name") else self.literal(initial, acc.dtype)
            backedges.append((len(self.lines), acc, update_value, initial))
            self.emit_line(f"%{acc.name} = phi {ty} [{initial}, %{preheader}], [{update}, %{latch}]")
        bound = ins.attrs["extent"]
        bound = self.values[bound.name] if hasattr(bound, "name") else bound
        cmp = self.temp(f"icmp slt i64 %{iv.name}, {bound}")
        self.emit_line(f"br i1 {cmp}, label %{body}, label %{end}")
        self.label(body)
        self.block(ins.body)
        # Nested loop results and constants may name aliases, not LLVM SSA
        # definitions. Their bindings are known only after emitting the body.
        for line, acc, value, initial in backedges:
            update = self.values[value.name]
            self.lines[line] = (f"  %{acc.name} = phi {LLVM_TYPES[acc.dtype]} "
                                f"[{initial}, %{preheader}], [{update}, %{latch}]")
        self.emit_line(f"br label %{latch}")
        self.label(latch)
        if ins.attrs.get('stop_after_update'):
            increment = self.temp(f"add i64 %{iv.name}, 1")
            self.emit_line(f"%{next_iv} = select i1 {self.values[ins.args[-1].name]}, "
                           f"i64 {bound}, i64 {increment}")
        else:
            self.emit_line(f"%{next_iv} = add i64 %{iv.name}, 1")
        loop_metadata = ''
        if ins.attrs.get('unroll') is False or 'unroll_count' in ins.attrs:
            node = 1000000 + int(latch[1:])
            policy = ('!"llvm.loop.unroll.disable"' if ins.attrs.get('unroll') is False else
                      f'!"llvm.loop.unroll.count", i32 {ins.attrs["unroll_count"]}')
            self.declarations.add(f'!{node} = distinct !{{!{node}, !{{{policy}}}}}')
            loop_metadata = f', !llvm.loop !{node}'
        self.emit_line(f"br label %{header}" + loop_metadata)
        self.label(end)
        for acc, result in zip(accs, results): self.values[result.name] = "%" + acc.name

    def pointer(self, collection, slot):
        if (collection, slot) in self.pointer_values:
            return self.pointer_values[(collection, slot)]
        address = self.temp(f"getelementptr ptr, ptr %{collection}, i64 {slot}")
        return self.temp(f"load ptr, ptr {address}, align 8")

    def block(self, instructions):
        for ins in instructions:
            if ins.op.startswith('fold_'):
                from .range_fold_codegen import emit_llvm
                emit_llvm(self, ins)
                continue
            if ins.op.startswith('pair64_'):
                from .paired_states import llvm_value
                self.values[ins.result.name] = llvm_value(self, ins)
                continue
            if ins.op.startswith('reference_'):
                from .reference_codegen import emit_llvm
                emit_llvm(self, ins)
                if hint := self.read_ahead.get(id(ins)):
                    from .indirect_streams import emit_llvm as read_ahead
                    read_ahead(self, hint)
                continue
            if ins.op.startswith('atomic_'):
                from .atomic_codegen import emit_llvm
                emit_llvm(self, ins)
                continue
            if ins.op == 'check':
                success, failure = self.name(), self.name()
                self.emit_line(f'br i1 {self.values[ins.args[0].name]}, label %{success}, label %{failure}')
                self.label(failure)
                self.emit_line(f'ret i32 {ins.attrs["status"]}')
                self.label(success)
                continue
            if ins.op == 'while':
                header, body, end = self.name(), self.name(), self.name()
                split = ins.attrs['condition_count']
                phase = ins.attrs.get('phase')
                if phase is not None:
                    before, latch, next_phase = self.current, self.name(), self.name()
                self.emit_line(f'br label %{header}')
                self.label(header)
                if phase is not None:
                    self.emit_line(f'%{phase.name} = phi i1 [false, %{before}], [%{next_phase}, %{latch}]')
                    self.values[phase.name] = '%' + phase.name
                self.block(ins.body[:split])
                self.emit_line(f'br i1 {self.values[ins.args[0].name]}, label %{body}, label %{end}')
                self.label(body)
                self.block(ins.body[split:])
                if phase is not None:
                    self.emit_line(f'br label %{latch}')
                    self.label(latch)
                    self.emit_line(f'%{next_phase} = xor i1 %{phase.name}, true')
                self.emit_line(f'br label %{header}')
                self.label(end)
                continue
            if ins.op in {"for", "reduce", "reduce_group"}:
                self.loop(ins)
                continue
            if ins.op == "if":
                then, end = self.name(), self.name()
                condition = self.values[ins.args[0].name]
                self.emit_line(f"br i1 {condition}, label %{then}, label %{end}")
                self.label(then)
                self.block(ins.body)
                self.emit_line(f"br label %{end}")
                self.label(end)
                continue
            if ins.op == "if_value":
                before = self.current
                then, end = self.name(), self.name()
                condition = self.values[ins.args[0].name]
                fallback = self.values[ins.args[2].name]
                self.emit_line(f"br i1 {condition}, label %{then}, label %{end}")
                self.label(then)
                self.block(ins.body)
                yes_block, yes = self.current, self.values[ins.args[1].name]
                self.emit_line(f"br label %{end}")
                self.label(end)
                ty = LLVM_TYPES[ins.result.dtype]
                self.emit_line(f"%{ins.result.name} = phi {ty} [{fallback}, %{before}], [{yes}, %{yes_block}]")
                self.values[ins.result.name] = "%" + ins.result.name
                continue
            if ins.op == "if_values":
                results = ins.attrs['results']
                count, split = len(results), ins.attrs['then_count']
                then, otherwise, end = self.name(), self.name(), self.name()
                self.emit_line(f'br i1 {self.values[ins.args[0].name]}, label %{then}, label %{otherwise}')
                self.label(then)
                self.block(ins.body[:split])
                yes_block = self.current
                yes = [self.values[v.name] for v in ins.args[1:1 + count]]
                self.emit_line(f'br label %{end}')
                self.label(otherwise)
                self.block(ins.body[split:])
                no_block = self.current
                no = [self.values[v.name] for v in ins.args[1 + count:]]
                self.emit_line(f'br label %{end}')
                self.label(end)
                for result, a, b in zip(results, yes, no):
                    self.emit_line(f'%{result.name} = phi {LLVM_TYPES[result.dtype]} [{a}, %{yes_block}], [{b}, %{no_block}]')
                    self.values[result.name] = '%' + result.name
                continue
            args = [self.values[v.name] for v in ins.args]
            if ins.op == "workspace_store":
                address = self.temp(f"getelementptr i8, ptr %workspace, i64 {args[0]}")
                ty = LLVM_TYPES[ins.args[1].dtype]
                self.emit_line(f"store {ty} {args[1]}, ptr {address}, align 1")
                continue
            if ins.op == "pack_copy4bytes":
                base = self.pointer("inputs", ins.attrs["input"])
                source = self.temp(f"getelementptr i8, ptr {base}, i64 {args[1]}")
                value = self.temp(f"load i32, ptr {source}, align 1")
                destination = self.temp(f"getelementptr i8, ptr %workspace, i64 {args[0]}")
                self.emit_line(f"store i32 {value}, ptr {destination}, align 1")
                continue
            if ins.op == "pack_store16bytes":
                address = self.temp(f"getelementptr i8, ptr %workspace, i64 {args[0]}")
                self.emit_line(f"store <16 x i8> {args[1]}, ptr {address}, align 1")
                continue
            if ins.op == "pack_store8halfs":
                address = self.temp(f"getelementptr i8, ptr %workspace, i64 {args[0]}")
                self.emit_line(f"store <8 x i16> {args[1]}, ptr {address}, align 2")
                continue
            if ins.op == "pack_store":
                packed_type = LLVM_TYPES[ins.args[1].dtype]
                alignment = 1 if ins.args[1].dtype in {"i8", "u8"} else (2 if ins.args[1].dtype in {'f16', 'bf16'} else 4)
                address = self.temp(f"getelementptr {packed_type}, ptr %workspace, i64 {args[0]}")
                self.emit_line(f"store {packed_type} {args[1]}, ptr {address}, align {alignment}")
                continue
            if ins.op in {"pack_store4", "store4"}:
                scalar = 'i32' if ins.args[1].dtype == 'v4i32' else 'float'
                base = '%workspace' if ins.op == 'pack_store4' else self.pointer('outputs', ins.attrs['output'])
                address = self.temp(f"getelementptr {scalar}, ptr {base}, i64 {args[0]}")
                self.emit_line(f"store <4 x {scalar}> {args[1]}, ptr {address}, align 4")
                continue
            if ins.op == "store":
                ty = LLVM_TYPES[ins.args[1].dtype]
                base = self.pointer("outputs", ins.attrs["output"])
                value = args[1]
                if ins.args[1].dtype == "bool":
                    ty = "i8"
                    value = self.temp(f"zext i1 {value} to i8")
                address = self.temp(f"getelementptr {ty}, ptr {base}, i64 {args[0]}")
                self.emit_line(f"store {ty} {value}, ptr {address}, align 1")
                continue
            dtype = ins.result.dtype
            ty = LLVM_TYPES[dtype]
            if ins.op == "constant":
                self.values[ins.result.name] = self.literal(ins.attrs["value"], dtype)
                continue
            if ins.op == "stride":
                self.values[ins.result.name] = self.stride_values[ins.attrs["slot"]]
                continue
            elif ins.op == "pack_load4":
                base = self.pointer("inputs", ins.attrs["input"])
                storage = ins.attrs.get('storage', 'f32')
                scalar = 'i8' if storage == 'bool' else LLVM_TYPES[storage]
                address = self.temp(f"getelementptr {scalar}, ptr {base}, i64 {args[0]}")
                expr = f"load <4 x {scalar}>, ptr {address}, align {4 if storage == 'f32' else 1}"
                if storage == 'bool':
                    value = self.temp(expr)
                    value = self.temp(f'icmp ne <4 x i8> {value}, zeroinitializer')
                    expr = f'zext <4 x i1> {value} to <4 x i32>'
                elif storage == 'bf16':
                    value = self.temp(f'zext <4 x i16> {self.temp(expr)} to <4 x i32>')
                    bits = self.temp(f'shl <4 x i32> {value}, <i32 16, i32 16, i32 16, i32 16>')
                    expr = f'bitcast <4 x i32> {bits} to <4 x float>'
            elif ins.op == "pack_load16bytes":
                base = self.pointer("inputs", ins.attrs["input"])
                address = self.temp(f"getelementptr i8, ptr {base}, i64 {args[0]}")
                expr = f"load <16 x i8>, ptr {address}, align 1"
            elif ins.op == "pack_load8halfs":
                base = self.pointer('inputs', ins.attrs['input'])
                address = self.temp(f"getelementptr i16, ptr {base}, i64 {args[0]}")
                expr = f"load <8 x i16>, ptr {address}, align 2"
            elif ins.op == "shuffle8halfs":
                mask = ', '.join(f"i32 {i}" for i in ins.attrs['mask'])
                expr = f"shufflevector <8 x i16> {args[0]}, <8 x i16> {args[1]}, <8 x i32> <{mask}>"
            elif ins.op == "shuffle16bytes":
                mask = ', '.join(f"i32 {i}" for i in ins.attrs['mask'])
                expr = f"shufflevector <16 x i8> {args[0]}, <16 x i8> {args[1]}, <16 x i32> <{mask}>"
            elif ins.op == "shuffle4":
                mask = ', '.join(f"i32 {i}" for i in ins.attrs['mask'])
                expr = f"shufflevector {ty} {args[0]}, {ty} {args[1]}, <4 x i32> <{mask}>"
            elif ins.op == "load":
                base = self.pointer("inputs", ins.attrs["input"])
                storage = "i8" if dtype == "bool" else ty
                address = self.temp(f"getelementptr {storage}, ptr {base}, i64 {args[0]}")
                expr = f"load {storage}, ptr {address}, align 1"
                if dtype == "bool":
                    loaded = self.temp(expr)
                    expr = f"icmp ne i8 {loaded}, 0"
            elif ins.op == 'table_load':
                address = self.temp(f"getelementptr [{max(1,ins.attrs['size'])} x {ty}], ptr @{ins.attrs['table']}, i64 0, i64 {args[0]}")
                expr = f'load {ty}, ptr {address}, align 1'
            elif ins.op == "workspace_load":
                address = self.temp(f"getelementptr i8, ptr %workspace, i64 {args[0]}")
                expr = f"load {ty}, ptr {address}, align 1"
            elif ins.op == 'bf16_decode':
                bits = self.temp(f'zext i16 {args[0]} to i32')
                bits = self.temp(f'shl i32 {bits}, 16')
                expr = f'bitcast i32 {bits} to float'
            elif ins.op == 'bf16_encode':
                narrow = self.temp(f'fptrunc double {args[0]} to float')
                bits = self.temp(f'bitcast float {narrow} to i32')
                wide = self.temp(f'fpext float {narrow} to double')
                self.declarations.add('declare double @llvm.fabs.f64(double)')
                a = self.temp(f'call double @llvm.fabs.f64(double {wide})')
                b = self.temp(f'call double @llvm.fabs.f64(double {args[0]})')
                down = self.temp(f'fcmp ogt double {a}, {b}')
                decrement = self.temp(f'zext i1 {down} to i32')
                truncated = self.temp(f'sub i32 {bits}, {decrement}')
                odd = self.temp(f'or i32 {truncated}, 1')
                inexact = self.temp(f'fcmp une double {wide}, {args[0]}')
                bits = self.temp(f'select i1 {inexact}, i32 {odd}, i32 {bits}')
                upper = self.temp(f'lshr i32 {bits}, 16')
                low = self.temp(f'and i32 {upper}, 1')
                bias = self.temp(f'add i32 {low}, 32767')
                rounded = self.temp(f'add i32 {bits}, {bias}')
                rounded = self.temp(f'lshr i32 {rounded}, 16')
                quiet = self.temp(f'or i32 {upper}, 64')
                nan = self.temp(f'fcmp uno double {args[0]}, {args[0]}')
                value = self.temp(f'select i1 {nan}, i32 {quiet}, i32 {rounded}')
                expr = f'trunc i32 {value} to i16'
            elif ins.op == 'fma':
                name = f'llvm.fma.{dtype}'
                self.declarations.add(f'declare {ty} @{name}({ty}, {ty}, {ty})')
                expr = f"call {ty} @{name}({', '.join(ty + ' ' + arg for arg in args)})"
            elif ins.op == "select":
                expr = f"select i1 {args[0]}, {ty} {args[1]}, {ty} {args[2]}"
            elif ins.op == "logical_not": expr = f"xor i1 {args[0]}, true"
            elif ins.op in {'bit_and', 'bit_or', 'bit_xor', 'shift_left', 'shift_right', 'trunc_div'}:
                opcode = {'bit_and': 'and', 'bit_or': 'or', 'bit_xor': 'xor',
                          'shift_left': 'shl', 'shift_right': 'ashr', 'trunc_div': 'sdiv'}[ins.op]
                expr = f"{opcode} {ty} {args[0]}, {args[1]}"
            elif ins.op in {"logical_and", "logical_or", "logical_xor"}:
                expr = f"{ins.op[8:]} i1 {args[0]}, {args[1]}"
            elif ins.op == 'bitcast':
                source = LLVM_TYPES[ins.args[0].dtype]
                if source == ty:
                    self.values[ins.result.name] = args[0]
                    continue
                expr = f'bitcast {source} {args[0]} to {ty}'
            elif ins.op == "cast":
                source = ins.args[0].dtype
                st = LLVM_TYPES[source]
                if ins.attrs.get("saturate"):
                    value = args[0]
                    mode = ins.attrs["rounding"]
                    if mode != "trunc":
                        name = "roundeven" if mode == "nearest_even" else mode
                        name = f"llvm.{name}.{source}"
                        self.declarations.add(f"declare {st} @{name}({st})")
                        value = self.temp(f"call {st} @{name}({st} {value})")
                    operation = "fptoui" if dtype == "u8" else "fptosi"
                    name = f"llvm.{operation}.sat.{ty}.{source}"
                    self.declarations.add(f"declare {ty} @{name}({st})")
                    expr = f"call {ty} @{name}({st} {value})"
                    self.emit_line(f"%{ins.result.name} = {expr}")
                    self.values[ins.result.name] = "%" + ins.result.name
                    continue
                if source.startswith("f") and dtype == "bool":
                    expr = f"fcmp une {st} {args[0]}, {self.literal(0, source)}"
                    self.emit_line(f"%{ins.result.name} = {expr}")
                    self.values[ins.result.name] = "%" + ins.result.name
                    continue
                if source.startswith("f") and dtype.startswith("f"):
                    widths = {'f16':16, 'f32':32, 'f64':64}
                    cast = "fpext" if widths[source] < widths[dtype] else "fptrunc"
                elif dtype.startswith("f"):
                    cast = "uitofp" if source in {"u8", "bool"} else "sitofp"
                elif dtype == "bool":
                    expr = f"icmp ne {st} {args[0]}, 0"
                    self.emit_line(f"%{ins.result.name} = {expr}")
                    self.values[ins.result.name] = "%" + ins.result.name
                    continue
                elif st == ty:
                    self.values[ins.result.name] = args[0]
                    continue
                else:
                    width = {"bool": 1, "i8": 8, "u8": 8, "i32": 32, "i64": 64}
                    cast = "trunc" if width[source] > width[dtype] else ("zext" if source in {"u8", "bool"} else "sext")
                expr = f"{cast} {st} {args[0]} to {ty}"
            elif ins.op in {"maximum", "minimum"}:
                if dtype.startswith("f"):
                    name = f"llvm.{ins.op}.{dtype}"
                    self.declarations.add(f"declare {ty} @{name}({ty}, {ty})")
                    expr = f"call {ty} @{name}({ty} {args[0]}, {ty} {args[1]})"
                else:
                    compare = ("u" if dtype == "u8" else "s") + ("gt" if ins.op == "maximum" else "lt")
                    condition = self.temp(f"icmp {compare} {ty} {args[0]}, {args[1]}")
                    expr = f"select i1 {condition}, {ty} {args[0]}, {ty} {args[1]}"
            elif ins.op in {'floor', 'ceil', 'trunc', 'round_even'}:
                name = 'roundeven' if ins.op == 'round_even' else ins.op
                self.declarations.add(f'declare {ty} @llvm.{name}.{dtype}({ty})')
                expr = f'call {ty} @llvm.{name}.{dtype}({ty} {args[0]})'
            elif ins.op == 'pow':
                function = 'powf' if dtype == 'f32' else 'pow'
                self.declarations.add(f'declare {ty} @{function}({ty}, {ty})')
                expr = f'call {ty} @{function}({ty} {args[0]}, {ty} {args[1]})'
            elif ins.op in {"exp", "log", "sqrt", "tanh", "sin", "cos", "abs"}:
                suffix = "f" if dtype == "f32" else ""
                function = f"llvm.fabs.{dtype}" if ins.op == "abs" else ins.op + suffix
                self.declarations.add(f"declare {ty} @{function}({ty})")
                expr = f"call {ty} @{function}({ty} {args[0]})"
            elif ins.op in {"lt", "gt", "le", "ge", "eq", "ne"}:
                source = ins.args[0].dtype
                prefix = ("fcmp u" if ins.op == "ne" else "fcmp o") if source.startswith("f") else "icmp "
                if not source.startswith("f") and ins.op not in {"eq", "ne"}: prefix += "u" if source == "u8" else "s"
                cmp = prefix + ins.op
                expr = f"{cmp} {LLVM_TYPES[source]} {args[0]}, {args[1]}"
            else:
                op = {"idiv": "sdiv", "rem": "srem", "div": "fdiv"}.get(ins.op, ins.op)
                if dtype.startswith("f") and ins.op in {"add", "sub", "mul"}: op = "f" + op
                expr = f"{op} {ty} {args[0]}, {args[1]}"
            self.emit_line(f"%{ins.result.name} = {expr}")
            self.values[ins.result.name] = "%" + ins.result.name
