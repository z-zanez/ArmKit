"""Compose a guarded resident-state lifetime into one shared-ZA stream."""
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

from .lowering import Instruction, Value
from .retained_streams import inline
from .sme_outline import stream_regions
from .vector_phases import definitions, uses, walk


def lower(program, target, *, peel_entry=False, origins=None,
          bfloat_preparation=False):
    if ('sme-fa64' not in target.features or not program.sve_bits
            or program.sve_bits != target.sve_bits or target.sve_bits != target.sme_bits):
        return program
    total = Counter(v for i in walk([*program.setup, *program.body]) for v in uses(i))
    occupied = {v.name for i in walk([*program.setup, *program.body])
                for v in (*definitions(i), *uses(i))}

    def state_region(ins, kind):
        if ins.op != 'if' or len(ins.args) != 1 or ins.result is not None:
            return False
        streams = [i for i in walk(ins.body) if i.op == 'arm_stream']
        return len(streams) == 1 and streams[0].attrs == {'shared_za': True, 'resident_state': kind}

    def candidate(load, loop, store, available):
        if origins is not None and loop.attrs.get('capture_entry_origin') not in origins:
            return None
        if not state_region(load, 'load') or not state_region(store, 'store') or load.args != store.args:
            return None
        extent = loop.attrs.get('extent')
        if (loop.op != 'for' or loop.attrs.get('start', 0) != 0 or loop.attrs.get('step', 1) != 1
                or loop.attrs.get('folded_integer_loop') or not isinstance(extent, Value) or extent.dtype != 'i64'):
            return None
        guard = available.get(load.args[0])
        if guard is None or guard.op != 'gt' or guard.args[0] != extent:
            return None
        zero = available.get(guard.args[1])
        if zero is None or zero.op != 'constant' or type(zero.attrs.get('value')) is not int or zero.attrs['value'] != 0:
            return None
        block = [*load.body, loop, *store.body]
        instructions = tuple(walk(block))
        declared = {v for i in instructions for v in definitions(i)}
        local = Counter(v for i in instructions for v in uses(i))
        if any(total[v] != local[v] for v in declared):
            return None
        captures = tuple(dict.fromkeys(v for i in instructions for v in uses(i) if v not in declared))
        if len(captures) > 16 or any(v.dtype != 'i64' for v in captures):
            return None
        try:
            body = inline(block, resident_io=True, bfloat_preparation=bfloat_preparation)
            if peel_entry:
                from .za_recurrence_entry import peel
                position = next(i for i, item in enumerate(body) if item.op == 'for'
                                and item.attrs.get('iv') == loop.attrs['iv'])
                entry = peel(body[position], occupied)
                if entry is None:
                    return None
                body = [*body[:position], *entry, *body[position+1:]]
            stream = Instruction('arm_stream', args=captures, attrs={
                'shared_za': True, 'retained_loop': True, 'returns_status': True,
                'retained_lifetime': True}, body=body)
            if loop.attrs.get('capture_entry_origin') is not None:
                stream.attrs['capture_entry_origin'] = loop.attrs['capture_entry_origin']
            stream_regions(SimpleNamespace(setup=(), body=[stream]))
        except (ValueError, KeyError):
            return None
        # Keep the same nonempty guard. Zero trips neither enter streaming nor
        # load/export ZA; one trip needs no separate fallback or transition pair.
        return replace(load, body=[stream])

    def rewrite(block, preceding):
        result, available, index = [], dict(preceding), 0
        while index < len(block):
            ins = block[index]
            selected = candidate(*block[index:index+3], available) if index+2 < len(block) else None
            if selected is not None:
                result.append(selected)
                index += 3
                continue
            if ins.op in {'if', 'for', 'if_value', 'if_values'}:
                attrs = dict(ins.attrs)
                if ins.op == 'if_values':
                    split = attrs['then_count']
                    first = rewrite(ins.body[:split], available)
                    body = first + rewrite(ins.body[split:], available)
                    attrs['then_count'] = len(first)
                else:
                    body = rewrite(ins.body, available)
                ins = replace(ins, attrs=attrs, body=body)
            result.append(ins)
            if ins.result is not None:
                available[ins.result] = ins
            index += 1
        return result

    return replace(program, body=rewrite(program.body, {i.result:i for i in program.setup if i.result is not None}))
