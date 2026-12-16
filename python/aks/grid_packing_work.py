"""Bound selected-read layout demand at actual lowered use sites.

The byte weights describe the shared physical representation at each source
read use, not measured traffic or all work of the ordinary private lowering.
Synthetic counting events exist only in this analysis copy of the IR.
"""
from dataclasses import replace

from .lowering import Instruction, Value
from .lowered_work import program_work


def layout_use_work(program, grid, sites, records):
    expected = {id(record) for record in records if record.layout is not None}
    covered = {id(record) for record in sites.values()}
    if expected != covered:
        return dict(status='unknown', reason='incomplete lowered read-use coverage', lower=0, upper=None)
    seen = set()
    def rewrite(block):
        result = []
        for instruction in block:
            attrs = instruction.attrs
            if instruction.op == 'if_values':
                # Inserting events changes the flattened branch boundary.
                split = attrs['then_count']
                yes = rewrite(instruction.body[:split])
                no = rewrite(instruction.body[split:])
                body = yes + no
                attrs = dict(attrs, then_count=len(yes))
            else:
                body = rewrite(instruction.body)
            result.append(replace(instruction, attrs=attrs, body=body))
            name = instruction.result.name if instruction.result is not None else None
            if name in sites:
                seen.add(name)
                size = sites[name].bytes
                if type(size) is not int or size < 0:
                    raise ValueError('invalid shared layout byte weight')
                # A bounded counting loop multiplies the event; it is never
                # emitted or expanded into one instruction per byte.
                result.append(Instruction('for',attrs={'extent':size,'iv':Value('_layout_weight_'+name,'i64')},
                    body=[Instruction('selected_layout_byte')]))
        return result
    counted = replace(program, setup=rewrite(program.setup), body=rewrite(program.body))
    if seen != set(sites):
        return dict(status='unknown', reason='lowered read-use site removed', lower=0, upper=None)
    work = program_work(counted, grid=grid)
    if work['operations'] is None:
        return dict(status='unknown', reason=work.get('reason'), lower=0, upper=None)
    value = work['operations'].get('selected_layout_byte',dict(lower=0,upper=0))
    return dict(status='exact' if value['lower']==value['upper'] else 'bounded', **value,
                scope='selected-read-layout-bytes-per-program', actual_memory_traffic=False,
                scalar_prefix_work_included=False)
