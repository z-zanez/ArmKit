"""Emission-only sharing of alpha-equivalent scalar-capture SME regions."""
from collections import defaultdict
from dataclasses import replace
import json
import math

from .lowering import Instruction, Value, iter_values
from .sme_outline import stream_regions


def pattern(stream, abstract=False):
    names = {v: ('arg', i, v.dtype) for i, v in enumerate(stream.args)}
    constants = []
    def encode(item):
        if isinstance(item, Value):
            if item not in names:
                names[item] = ('local', len(names), item.dtype)
            return names[item]
        if isinstance(item, dict):
            return {k: encode(v) for k, v in sorted(item.items()) if k != '_outline_key'}
        if isinstance(item, (tuple, list)):
            return [encode(v) for v in item]
        if item is None or type(item) in (str, int, float, bool):
            return item
        raise TypeError('unsupported outline metadata')
    def instruction(ins):
        attrs = dict(ins.attrs)
        if ins.op == 'constant' and ins.result.dtype == 'i64':
            if type(attrs.get('value')) is not int:
                raise TypeError('noninteger address constant')
            constants.append(attrs['value'])
            if abstract:
                attrs['value'] = '<i64>'
        return [ins.op, encode(ins.result), encode(ins.args), encode(attrs),
                [instruction(child) for child in ins.body]]
    key = json.dumps([len(stream.args), encode(stream.attrs),
                      [instruction(i) for i in stream.body]], sort_keys=True)
    return key, constants


def prepare(program):
    streams = stream_regions(program)
    groups = defaultdict(list)
    def walk(block):
        for ins in block:
            yield ins
            yield from walk(ins.body)
    occupied = {v.name for ins in walk(program.setup + program.body)
                for v in iter_values((ins.result, ins.args, ins.attrs))}
    serial = 0
    def fresh():
        nonlocal serial
        while True:
            serial += 1
            name = 'outlined_address_' + str(serial)
            if name not in occupied:
                occupied.add(name)
                return Value(name, 'i64')
    for stream in streams:
        if any(i.op in {'arm_stream', 'arm_tile'} for i in walk(stream.body)):
            continue
        try:
            key, constants = pattern(stream, True)
        except TypeError:
            continue
        groups[key].append((stream, constants))
    replacements = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        columns = list(zip(*(constants for _, constants in members)))
        varying = [i for i, column in enumerate(columns) if len(set(column)) > 1]
        classes = {}
        slots = {}
        safe = True
        for i in varying:
            column = columns[i]
            differences = tuple(value - column[0] for value in column)
            scale = math.gcd(*differences)
            if next(value for value in differences if value) < 0:
                scale = -scale
            ordinals = tuple(value // scale for value in differences)
            if any(not -(2**63) <= value < 2**63 for value in (*column, *differences, *ordinals, scale)):
                safe = False
                break
            if ordinals not in classes:
                classes[ordinals] = len(classes), ordinals
            number, _ = classes[ordinals]
            slots[i] = number, scale, column[0]
        if not safe or len(classes) > 8:
            continue
        for member_index, (stream, _) in enumerate(members):
            captures = tuple(fresh() for _ in classes)
            prefix = [Instruction('constant', captures[number], attrs={'value': values[member_index]})
                      for number, values in classes.values()]
            position = 0
            def rewrite(block):
                nonlocal position
                result = []
                for ins in block:
                    if ins.op == 'constant' and ins.result.dtype == 'i64':
                        selected = slots.get(position)
                        position += 1
                        if selected is not None:
                            number, stride, origin = selected
                            scale, offset, product = fresh(), fresh(), fresh()
                            result.extend((Instruction('constant', scale, attrs={'value': stride}),
                                           Instruction('mul', product, (captures[number], scale)),
                                           Instruction('constant', offset, attrs={'value': origin}),
                                           Instruction('add', ins.result, (product, offset))))
                            continue
                    attrs = dict(ins.attrs)
                    if ins.op in {'if_values', 'while'}:
                        boundary = 'then_count' if ins.op == 'if_values' else 'condition_count'
                        split = attrs[boundary]
                        first = rewrite(ins.body[:split])
                        body = first + rewrite(ins.body[split:])
                        attrs[boundary] = len(first)
                    else:
                        body = rewrite(ins.body)
                    result.append(replace(ins, attrs=attrs, body=body))
                return result
            changed = replace(stream, args=(*stream.args, *captures), body=rewrite(stream.body))
            key, _ = pattern(changed)
            replacements[id(stream)] = prefix + [replace(changed, attrs={**changed.attrs, '_outline_key': key})]
    def rewrite_calls(block):
        result = []
        for ins in block:
            if id(ins) in replacements:
                result.extend(replacements[id(ins)])
                continue
            attrs = dict(ins.attrs)
            if ins.op in {'if_values', 'while'}:
                boundary = 'then_count' if ins.op == 'if_values' else 'condition_count'
                split = attrs[boundary]
                first = rewrite_calls(ins.body[:split])
                body = first + rewrite_calls(ins.body[split:])
                attrs[boundary] = len(first)
            else:
                body = rewrite_calls(ins.body)
            result.append(replace(ins, attrs=attrs, body=body))
        return result
    changed = replace(program, setup=rewrite_calls(program.setup), body=rewrite_calls(program.body))
    stream_regions(changed)
    return changed


def helpers(streams):
    names, unique, keys = {}, [], {}
    for stream in streams:
        key = stream.attrs.get('_outline_key')
        if key is None or key not in keys:
            name = 'aks_sme_panel_' + str(len(unique))
            unique.append(stream)
            if key is not None:
                keys[key] = name
        else:
            name = keys[key]
        names[id(stream)] = name
    return names, unique
