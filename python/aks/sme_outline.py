"""Closed scalar-call regions shared by the SME source and LLVM emitters."""

from dataclasses import replace

from .lowering import Value


def coalesce_preparation(program):
    """Emission-only view; preparation metadata still describes the original ABI."""
    if not program.schedule.streaming_packing:
        return program
    if any(node.op == 'batched_matmul' for node in program.kernel.nodes):
        # Batch lowering already coalesces dependent packing inside each stream.
        return program
    stream_regions(program)

    def inline(block):
        result = []
        for ins in block:
            if ins.op in ('pack_load4', 'pack_store4', 'shuffle4'):
                raise ValueError('non-streaming vector instruction in streaming preparation')
            if ins.op == 'arm_stream':
                result.extend(inline(ins.body))
            else:
                result.append(replace(ins, body=inline(ins.body)) if ins.body else ins)
        return result

    return replace(program, setup=[], body=inline(program.setup) + program.body, preparations=())


def ordinary_driver(program):
    if program.sve_bits is not None:
        return True
    if any(node.op == 'batched_matmul' for node in program.kernel.nodes): return True
    return (program.schedule.panel_columns or program.schedule.panel_rows or
            (program.schedule.za_pack and not program.body) or
            any(ins.op == 'arm_stream' for ins in program.body))


def call_regions(program, kind):
    regions = []

    def validate(block, available):
        available = set(available)
        def require(values):
            for value in values:
                if isinstance(value, Value) and value.name not in available:
                    raise ValueError('unbound SME tile value: ' + value.name)

        def define(values):
            for value in values:
                if value.name in available:
                    raise ValueError('duplicate SME tile value: ' + value.name)
                available.add(value.name)

        for ins in block:
            if ins.op == 'arm_tile' and kind == 'arm_stream':
                if ins.result is not None or any(v.dtype != 'i64' for v in ins.args) or len({v.name for v in ins.args}) != len(ins.args):
                    raise ValueError('nested SME tiles require unique scalar i64 arguments and no result')
                require(ins.args)
                validate(ins.body, {v.name for v in ins.args})
                continue
            if ins.op in ('arm_tile', 'arm_stream'):
                raise ValueError('nested SME tile regions are unsupported')
            if ins.op == 'if_value':
                if len(ins.args) != 3 or ins.result is None:
                    raise ValueError('invalid SME conditional value')
                condition, yes, no = ins.args
                if condition.dtype != 'bool' or yes.dtype != no.dtype or yes.dtype != ins.result.dtype:
                    raise ValueError('invalid SME conditional types')
                require((condition, no))
                after = validate(ins.body, available)
                if yes.name not in after:
                    raise ValueError('unbound SME conditional result: ' + yes.name)
                define((ins.result,))
                continue
            if ins.op == 'if_values':
                results, split = ins.attrs['results'], ins.attrs['then_count']
                count = len(results)
                if (ins.result is not None or not count or len(ins.args) != 1 + 2 * count or
                        type(split) is not int or not 0 <= split <= len(ins.body)):
                    raise ValueError('invalid SME conditional values')
                condition = ins.args[0]
                yes, no = ins.args[1:1 + count], ins.args[1 + count:]
                if condition.dtype != 'bool' or any(a.dtype != b.dtype or a.dtype != r.dtype
                                                    for a, b, r in zip(yes, no, results)):
                    raise ValueError('invalid SME conditional types')
                require((condition,))
                then = validate(ins.body[:split], available)
                otherwise = validate(ins.body[split:], available)
                if any(v.name not in scope for values, scope in ((yes, then), (no, otherwise)) for v in values):
                    raise ValueError('unbound SME conditional branch result')
                if len({v.name for v in results}) != count:
                    raise ValueError('duplicate SME conditional result')
                define(results)
                continue
            if ins.op in {'reduce', 'reduce_group'}:
                if ins.op == 'reduce':
                    accs, results = (ins.attrs['acc'],), (ins.result,)
                    initials = (ins.attrs.get('initial', 0),)
                    if ins.result is None:
                        raise ValueError('invalid SME loop-carried result')
                else:
                    accs, results = ins.attrs['accs'], ins.attrs['results']
                    initials = ins.attrs.get('initials', (ins.attrs.get('initial', 0),) * len(accs))
                if not len(accs) == len(results) == len(initials) == len(ins.args):
                    raise ValueError('invalid SME loop-carried values')
                if any(a.dtype != r.dtype or a.dtype != u.dtype or
                       isinstance(i, Value) and i.dtype != a.dtype
                       for a, r, u, i in zip(accs, results, ins.args, initials)):
                    raise ValueError('invalid SME loop-carried types')
                require((*initials, ins.attrs['extent']))
                local = (*accs, ins.attrs['iv'])
                if len({v.name for v in local}) != len(local) or any(v.name in available for v in local):
                    raise ValueError('duplicate SME tile loop value')
                after = validate(ins.body, available | {v.name for v in local})
                if any(v.name not in after for v in ins.args):
                    raise ValueError('unbound SME tile loop update')
                define(results)
                continue
            uses = list(ins.args)
            uses += [v for key, v in ins.attrs.items() if key != 'iv' and isinstance(v, Value)]
            for value in uses:
                if value.name not in available:
                    raise ValueError('unbound SME tile value: ' + value.name)
            if ins.body:
                if ins.op not in ('for', 'if'):
                    raise ValueError('unsupported SME tile control region: ' + ins.op)
                inner = available | ({ins.attrs['iv'].name} if ins.op == 'for' else set())
                validate(ins.body, inner)
            if ins.result is not None:
                if ins.result.name in available:
                    raise ValueError('duplicate SME tile value: ' + ins.result.name)
                available.add(ins.result.name)
        return available

    def collect(block):
        for ins in block:
            if ins.op == kind:
                if ins.attrs.get('returns_status') and (kind != 'arm_stream'
                        or ins.attrs.get('returns_status') is not True
                        or ins.attrs.get('shared_za') is not True
                        or ins.attrs.get('retained_loop') is not True
                        or ins.attrs.get('bf16_mode')):
                    raise ValueError('invalid checked streaming region contract')
                if ins.result is not None or any(v.dtype != 'i64' for v in ins.args):
                    raise ValueError('SME tile regions require scalar i64 arguments and no result')
                if len({v.name for v in ins.args}) != len(ins.args):
                    raise ValueError('duplicate SME tile argument')
                validate(ins.body, {v.name for v in ins.args})
                regions.append(ins)
            else:
                collect(ins.body)

    collect(program.setup)
    collect(program.body)
    return regions


def tile_regions(program):
    return call_regions(program, 'arm_tile')


def stream_regions(program):
    return call_regions(program, 'arm_stream')
