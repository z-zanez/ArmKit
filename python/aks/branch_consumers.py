"""Consume grouped exp values within their exclusive vector branches."""
from dataclasses import replace

from .lowering import Value, iter_values


_TAIL = frozenset('constant add sub mul idiv rem cast arm_add arm_maximum arm_minimum '
    'arm_bfloat_round arm_half_bits arm_integer_select arm_integer_shift_left '
    'arm_integer_bit_or arm_workspace_store_i32 arm_workspace_store arm_splat_i32 arm_reinterpret_i32 '
    'arm_integer_and arm_integer_add arm_shift_right_i32 arm_reinterpret_f32 '
    'arm_reinterpret_bf16 arm_load_bf16 arm_mopa_bf16'.split())


def _finite_round(driver, predicate, value, body):
    def integer(number):
        return driver.emit(body, 'arm_splat_i32', 'vi32', driver.const(body, number, 'i32'))

    bits = driver.emit(body, 'arm_reinterpret_i32', 'vi32', value)
    upper = driver.emit(body, 'arm_shift_right_i32', 'vi32', predicate, bits, bits=16)
    lsb = driver.emit(body, 'arm_integer_and', 'vi32', predicate, upper, integer(1))
    rounded = driver.emit(body, 'arm_integer_add', 'vi32', predicate, bits, integer(0x7fff))
    rounded = driver.emit(body, 'arm_integer_add', 'vi32', predicate, rounded, lsb)
    rounded = driver.emit(body, 'arm_integer_and', 'vi32', predicate, rounded, integer(-65536))
    return driver.emit(body, 'arm_reinterpret_f32', 'vf32', rounded, finite_bfloat_round=True,
                       finite_round_source=value, finite_round_predicate=predicate)


def _remap(item, mapping):
    if isinstance(item, Value):
        return mapping.get(item, item)
    if isinstance(item, dict):
        return {key: _remap(value, mapping) for key, value in item.items()}
    if isinstance(item, tuple):
        return tuple(_remap(value, mapping) for value in item)
    if isinstance(item, list):
        return [_remap(value, mapping) for value in item]
    return item


def _outputs(ins):
    values = set(ins.attrs.get('results', ()))
    if ins.result is not None:
        values.add(ins.result)
    return values


def lower_exp_consumers(driver, instructions, live_out=()):
    """Sink a bounded flat consumer without moving its rounding or effects."""
    live_out = set(live_out)
    live, reversed_block = set(live_out), []
    for ins in reversed(instructions):
        after = live - _outputs(ins)
        if ins.op == 'if_values':
            count, split = len(ins.attrs['results']), ins.attrs['then_count']
            yes = lower_exp_consumers(driver, ins.body[:split], after | set(ins.args[1:1 + count]))
            no = lower_exp_consumers(driver, ins.body[split:], after | set(ins.args[1 + count:]))
            ins = replace(ins, body=yes + no, attrs={**ins.attrs, 'then_count': len(yes)})
        elif ins.body:
            nested_live = after | set(iter_values(ins.args)) | set(iter_values(ins.attrs))
            ins = replace(ins, body=lower_exp_consumers(driver, ins.body, nested_live))
        reversed_block.append(ins)
        live = after | set(iter_values(ins.args)) | set(iter_values(ins.attrs))
    block = list(reversed(reversed_block))

    for index, branch in enumerate(block):
        if branch.op != 'if_values' or branch.attrs.get('math_group') != 'exp-values':
            continue
        tail = block[index + 1:]
        if not tail or len(tail) > 128 or any(ins.body or ins.op not in _TAIL for ins in tail):
            continue
        merged = branch.attrs['results']
        count, split = len(merged), branch.attrs['then_count']
        yes, no = branch.args[1:1 + count], branch.args[1 + count:]
        definitions = {ins.result: ins for ins in branch.body[:split] if ins.result is not None}
        finite = {}
        # The exp guard proves its direct fast-arm results normal on these
        # lanes. Retain that fact independently of the final arithmetic opcode.
        # It does not apply to a suffix, another predicate, or the repair arm.
        normal_predicate = branch.attrs.get('normal_exp_predicate')
        for result, fast in zip(merged, yes):
            final = definitions.get(fast)
            if isinstance(normal_predicate, Value) and normal_predicate.dtype == 'vpred':
                finite[result] = normal_predicate
            elif normal_predicate is None and final is not None and final.op == 'arm_fma':
                # Legacy grouped-exp IR encoded the predicate in its last FMA.
                finite[result] = final.args[0]
        selected = [ins for ins in tail if ins.op == 'arm_bfloat_round'
                    and finite.get(ins.args[1]) == ins.args[0]]
        if not selected:
            continue
        # Keep effect order and export only SSA values used outside this block.
        escaped = [value for value in merged if value in live_out]
        escaped += [ins.result for ins in tail if ins.result is not None and ins.result in live_out]
        arms, mappings = [], []
        for fast_arm, original, values in ((True, branch.body[:split], yes),
                                           (False, branch.body[split:], no)):
            arm, mapping = list(original), dict(zip(merged, values))
            for ins in tail:
                args, attrs = _remap(ins.args, mapping), _remap(ins.attrs, mapping)
                if fast_arm and ins.op == 'arm_bfloat_round' and finite.get(ins.args[1]) == ins.args[0]:
                    # The grouped-exp guard proves finite active lanes only for
                    # its direct result under the same predicate, not a suffix.
                    mapping[ins.result] = _finite_round(driver, args[0], args[1], arm)
                else:
                    result = driver.value(ins.result.dtype) if ins.result is not None else None
                    arm.append(replace(ins, result=result, args=args, attrs=attrs))
                    if ins.result is not None:
                        mapping[ins.result] = result
            arms.append(arm)
            mappings.append(mapping)
        fused = replace(branch,
            args=(branch.args[0], *(mappings[0][v] for v in escaped), *(mappings[1][v] for v in escaped)),
            # Exported values now include consumer results: discard the fact
            # rather than incorrectly describing them as direct exp outputs.
            attrs={**{k: v for k, v in branch.attrs.items() if k != 'normal_exp_predicate'},
                   'results': tuple(escaped), 'then_count': len(arms[0])},
            body=arms[0] + arms[1])
        return block[:index] + [fused]
    return block
