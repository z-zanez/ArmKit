"""One scalar-call boundary for independent grouped SVE trigonometric repairs."""

from .codegen import C_TYPES, LLVM_TYPES


_PURE = frozenset({'constant', 'arm_abs', 'arm_splat', 'arm_lt',
    'arm_logical_not', 'arm_select', 'arm_fma', 'arm_sub', 'arm_reinterpret_i32',
    'arm_trig_select', 'arm_trig_square', 'arm_trig_mad', 'arm_mul', 'arm_any'})


def _walk(instructions):
    for ins in instructions:
        yield ins
        yield from _walk(ins.body)


def _lane_repair(ins, lanes):
    if (ins.op != 'reduce' or ins.result is None or ins.result.dtype != 'vf32'
            or ins.attrs.get('extent') != lanes or len(ins.body) != 6):
        return None
    chosen, active, zero, branch, splat, update = ins.body
    if [n.op for n in ins.body] != [
            'arm_lane_predicate', 'arm_any', 'constant', 'if_value', 'arm_splat', 'arm_select']:
        return None
    if len(branch.body) != 2 or len(chosen.args) != 2:
        return None
    extract, scalar = branch.body
    if (extract.op != 'arm_extract' or scalar.op not in ('sin', 'cos')
            or extract.result is None or scalar.result is None
            or extract.result.dtype != 'f32' or scalar.result.dtype != 'f32'
            or len(extract.args) != 2
            or chosen.args[1] != ins.attrs.get('iv')
            or active.args != (chosen.result,)
            or extract.args[0] != chosen.result or scalar.args != (extract.result,)
            or branch.args != (active.result, scalar.result, zero.result)
            or splat.args != (branch.result,)
            or update.args != (chosen.args[0], chosen.result, splat.result, ins.attrs.get('acc'))
            or ins.args != (update.result,)):
        return None
    return chosen, branch, extract, scalar, splat, update


def match_group(ins, lanes):
    if (ins.op != 'if' or len(ins.args) != 1
            or ins.attrs.get('math_group') not in ('sin-repair', 'cos-repair')):
        return None
    nodes = list(_walk(ins.body))
    repairs = [node for node in nodes if node.op == 'reduce']
    if not repairs or any(_lane_repair(node, lanes) is None for node in repairs):
        return None
    if any(node.op in ('check', 'while', 'for', 'if_values', 'reduce_group')
           or node.op.startswith(('atomic_', 'reference_')) for node in nodes):
        return None
    definitions, uses = set(), {}
    for node in nodes:
        if node.result is not None:
            definitions.add(node.result.name)
        for key in ('iv', 'acc'):
            if key in node.attrs:
                definitions.add(node.attrs[key].name)
        for value in (*node.args, node.attrs.get('initial'), node.attrs.get('extent')):
            if hasattr(value, 'name'):
                uses.setdefault(value.name, value)
    if any(value.dtype not in C_TYPES or value.dtype not in LLVM_TYPES
           for name, value in uses.items() if name not in definitions):
        return None
    indices = [i for i, node in enumerate(ins.body) if node.op == 'if_value']
    if not indices:
        return None
    prefix, records, delayed = [], [], set()
    for node in ins.body[:indices[-1] + 1]:
        if any(value.name in delayed for value in node.args):
            return None
        if node.op == 'if_value':
            if len(node.body) != 1 or node.result is None or node.result.dtype != 'vf32':
                return None
            reduction = node.body[0]
            match = _lane_repair(reduction, lanes)
            if match is None or node.args[1:] != (reduction.result, reduction.attrs['initial']):
                return None
            needed = next((p for p in reversed(prefix) if p.result == node.args[0]), None)
            if needed is None or needed.op != 'arm_any' or needed.args != (match[0].args[0],):
                return None
            if match[3].op + '-repair' != ins.attrs['math_group']:
                return None
            records.append((node, reduction, match))
            delayed.update((node.result.name, reduction.result.name))
        elif node.op in _PURE and not node.body:
            prefix.append(node)
        else:
            return None
    return prefix, records, ins.body[indices[-1] + 1:]


def emit_llvm(emitter, ins, matched, lanes):
    prefix, records, consumer = matched
    yes, end = emitter.name(), emitter.name()
    emitter.emit_line(f'br i1 {emitter.values[ins.args[0].name]}, label %{yes}, label %{end}')
    emitter.label(yes)
    # Restore staging storage on each cold-path iteration, not at function exit.
    saved = emitter.temp(emitter.intrinsic('llvm.stacksave', 'ptr', [], []))
    count = len(records)
    name = 'aks_scalar_group_' + records[0][0].result.name
    operation = records[0][2][3].op
    metadata = 1000000000 + int(records[0][0].result.name[1:])
    emitter.declarations.add(f'declare float @{operation}f(float)')
    emitter.declarations.add(f'!{metadata} = distinct !{{!{metadata}, !{{!"llvm.loop.unroll.disable"}}, '
                             '!{!"llvm.loop.vectorize.enable", i1 false}}')
    emitter.declarations.add(f'''define internal aarch64_sve_vector_pcs void @{name}(ptr %values, ptr %results, ptr %flags, ptr %needed) noinline {{
entry:
  br label %group
group:
  %g = phi i64 [0, %entry], [%nextg, %advancegroup]
  %neededptr = getelementptr i32, ptr %needed, i64 %g
  %neededval = load i32, ptr %neededptr, align 4
  %activegroup = icmp ne i32 %neededval, 0
  %base = mul i64 %g, {lanes}
  br i1 %activegroup, label %lane, label %advancegroup
lane:
  %l = phi i64 [0, %group], [%nextl, %advance]
  %index = add i64 %base, %l
  %flagptr = getelementptr i32, ptr %flags, i64 %index
  %flag = load i32, ptr %flagptr, align 4
  %active = icmp ne i32 %flag, 0
  br i1 %active, label %correct, label %advance
correct:
  %inputptr = getelementptr float, ptr %values, i64 %index
  %input = load float, ptr %inputptr, align 4
  %output = call float @{operation}f(float %input)
  %outputptr = getelementptr float, ptr %results, i64 %index
  store float %output, ptr %outputptr, align 4
  br label %advance
advance:
  %nextl = add i64 %l, 1
  %more = icmp ult i64 %nextl, {lanes}
  br i1 %more, label %lane, label %advancegroup, !llvm.loop !{metadata}
advancegroup:
  %nextg = add i64 %g, 1
  %moregroups = icmp ult i64 %nextg, {count}
  br i1 %moregroups, label %group, label %end
end:
  ret void
}}''')
    emitter.block(prefix)
    values = emitter.temp(f'alloca [{count * lanes} x float], align 16')
    results = emitter.temp(f'alloca [{count * lanes} x float], align 16')
    flags = emitter.temp(f'alloca [{count * lanes} x i32], align 16')
    needed = emitter.temp(f'alloca [{count} x i32], align 16')
    for index, (branch, reduction, match) in enumerate(records):
        output = emitter.temp(f'getelementptr float, ptr {results}, i64 {index * lanes}')
        emitter.emit_line(f'store {emitter.vf} {emitter.values[reduction.attrs["initial"].name]}, ptr {output}, align 16')
        active = emitter.values[branch.args[0].name]
        active_i32 = emitter.temp(f'zext i1 {active} to i32')
        group = emitter.temp(f'getelementptr i32, ptr {needed}, i64 {index}')
        emitter.emit_line(f'store i32 {active_i32}, ptr {group}, align 4')
        active_label, next_label = emitter.name(), emitter.name()
        emitter.emit_line(f'br i1 {active}, label %{active_label}, label %{next_label}')
        emitter.label(active_label)
        source = emitter.temp(f'getelementptr float, ptr {values}, i64 {index * lanes}')
        flagptr = emitter.temp(f'getelementptr i32, ptr {flags}, i64 {index * lanes}')
        emitter.emit_line(f'store {emitter.vf} {emitter.values[match[2].args[1].name]}, ptr {source}, align 16')
        flagval = emitter.temp(f'zext {emitter.vp} {emitter.values[match[0].args[0].name]} to <vscale x 4 x i32>')
        emitter.emit_line(f'store <vscale x 4 x i32> {flagval}, ptr {flagptr}, align 16')
        emitter.emit_line(f'br label %{next_label}')
        emitter.label(next_label)
    emitter.emit_line(f'call aarch64_sve_vector_pcs void @{name}(ptr {values}, ptr {results}, ptr {flags}, ptr {needed})')
    for index, (branch, _, _) in enumerate(records):
        output = emitter.temp(f'getelementptr float, ptr {results}, i64 {index * lanes}')
        emitter.values[branch.result.name] = emitter.temp(f'load {emitter.vf}, ptr {output}, align 16')
    emitter.block(consumer)
    emitter.emit_line(emitter.intrinsic('llvm.stackrestore', 'void', ['ptr'], [saved]))
    emitter.emit_line(f'br label %{end}')
    emitter.label(end)


def emit_c(emitter, ins, matched, lanes, depth):
    prefix, records, consumer = matched
    count = len(records)
    name = 'aks_scalar_group_' + records[0][0].result.name
    operation = records[0][2][3].op
    declaration = [
        f'static __attribute__((noinline, aarch64_sve_pcs)) void {name}(const float *values, float *results,',
        '    const uint32_t *indices, const uint32_t *counts) {',
        f'  for (int group = 0; group < {count}; ++group) {{',
        '#if defined(__clang__)',
        '#pragma clang loop unroll(disable) vectorize(disable) interleave(disable)',
        '#elif defined(__GNUC__)', '#pragma GCC unroll 1', '#endif',
        '    for (uint32_t lane = 0; lane < counts[group]; ++lane) {',
        f'      uint32_t base = group * {lanes};',
        f'      results[base + indices[base + lane]] = {operation}f(values[base + lane]);',
        '    }', '  }', '}']
    emitter.repair_definitions.append('\n'.join(declaration))
    pad = '  ' * depth
    emitter.lines.append(pad + f'if ({ins.args[0].name}) {{')
    emitter.block(prefix, 1)
    emitter.lines += [f'  float aks_phase_values[{count*lanes}], aks_phase_results[{count*lanes}];',
        f'  uint32_t aks_phase_indices[{count*lanes}], aks_phase_counts[{count}];']
    for index, (branch, reduction, match) in enumerate(records):
        flag, value = match[0].args[0].name, match[2].args[1].name
        emitter.lines += [
            f'  svst1_f32(svptrue_b32(), aks_phase_results + {index*lanes}, {reduction.attrs["initial"].name});',
            f'  aks_phase_counts[{index}] = svcntp_b32(svptrue_b32(), {flag});',
            f'  if ({branch.args[0].name}) {{',
            f'    svbool_t aks_compact_active = svwhilelt_b32_u64(0, aks_phase_counts[{index}]);',
            f'    svst1_f32(aks_compact_active, aks_phase_values + {index*lanes}, svcompact_f32({flag}, {value}));',
            f'    svst1_u32(aks_compact_active, aks_phase_indices + {index*lanes},',
            f'        svcompact_u32({flag}, svindex_u32(0, 1)));',
            '  }']
    emitter.lines.append(f'  {name}(aks_phase_values, aks_phase_results, aks_phase_indices, aks_phase_counts);')
    for index, (branch, _, _) in enumerate(records):
        emitter.lines.append(f'  svfloat32_t {branch.result.name} = svld1_f32(svptrue_b32(), aks_phase_results + {index*lanes});')
    emitter.block(consumer, 1)
    emitter.lines.append(pad + '}')
