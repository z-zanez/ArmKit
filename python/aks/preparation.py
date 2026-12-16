"""Explicit operand preparation regions and per-launch sharing analysis.

This describes data dependencies, not a persistent cache of mutable inputs.
Execution still uses private per-task packing until the staged runtime consumes
the plan. The analysis never claims that fewer packed bytes imply lower latency.
"""

from dataclasses import dataclass
import hashlib
import json

from .ir import Kernel
from .partition import _input_view
from .transforms import common_subexpressions
from .workspace import ADDRESS_ARGUMENT, ADDRESS_OPERATIONS
from .memory_regions import validate_preparation_storage


@dataclass(frozen=True)
class PreparationRegion:
    operand: object
    buffer: int
    size: int
    start: int
    stop: int
    layout: tuple

    def __post_init__(self):
        from .sme_operand_fusion import computed_operand, computed_half_operand, computed_int8_operand
        kind = dict(self.layout).get('kind')
        computed = ((kind == 'computed-vector' and computed_operand(self.operand))
                    or (kind == 'computed-words' and (computed_half_operand(self.operand)
                                                    or computed_int8_operand(self.operand))))
        if (any(type(v) is not int or v < 0 for v in (self.buffer, self.size, self.start, self.stop))
                or self.stop <= self.start or not (_input_view(self.operand) or computed)):
            raise ValueError('preparation requires an input view or pure computed operand and a nonempty setup region')
        if len(dict(self.layout)) != len(self.layout):
            raise ValueError('duplicate preparation layout fields')

    def to_dict(self):
        return dict(operand=Kernel('operand', self.operand).to_dict(include_sources=False),
                    buffer=self.buffer, size=self.size, start=self.start, stop=self.stop,
                    layout=dict(self.layout))


def _definitions(instructions):
    result = set()
    for ins in instructions:
        if ins.result is not None:
            result.add(ins.result.name)
        if 'iv' in ins.attrs:
            result.add(ins.attrs['iv'].name)
        result.update(_definitions(ins.body))
    return result


def _reads(instructions):
    result = set()
    for ins in instructions:
        result.update(v.name for v in ins.args)
        for name in ('extent',):
            value = ins.attrs.get(name)
            if hasattr(value, 'name'):
                result.add(value.name)
        result.update(_reads(ins.body))
    return result


def validate_preparations(program):
    """Check that declared producers form independent, complete setup regions."""
    from .atomic_memory import validate_program
    from .reference_memory import validate_program as validate_references
    validate_program(program)
    validate_references(program)
    validate_preparation_storage(program)
    covered, buffers, spans = set(), set(), []
    for region in program.preparations:
        if region.stop > len(program.setup):
            raise ValueError('preparation region exceeds setup')
        span = set(range(region.start, region.stop))
        if covered & span or (region.size and region.buffer in buffers):
            raise ValueError('overlapping preparation regions or duplicate buffers')
        covered.update(span)
        if region.size:
            buffers.add(region.buffer)
        if (region.buffer, region.size, True) not in program.allocations:
            raise ValueError('preparation requires a pinned allocation')
        if region.buffer + region.size > program.workspace_bytes:
            raise ValueError('preparation exceeds workspace')
        if any(region.size and max(region.buffer, start) < min(region.buffer + region.size, end)
               for start, end in spans):
            raise ValueError('preparation allocations overlap')
        spans.append((region.buffer, region.buffer + region.size))
        block = program.setup[region.start:region.stop]
        if _reads(block) - _definitions(block):
            raise ValueError('preparation depends on another setup region')
        # Lowering may clone the graph. Kernel input names are unique and
        # their ABI positions, tensor types and reference kinds must agree.
        declared = {(n.attr('name'), n.type, n.op) for n in Kernel('operand', region.operand).inputs}
        inputs = {i for i, n in enumerate(program.kernel.inputs)
                  if (n.attr('name'), n.type, n.op) in declared}
        if len(inputs) != len(declared):
            raise ValueError('preparation declares an input outside the kernel interface')
        roots = {name: {base} for name, base, _, _ in program.workspace_references}
        writes = set()

        def effects(instructions):
            for ins in instructions:
                if 'output' in ins.attrs:
                    raise ValueError('preparation must not write user outputs')
                if 'input' in ins.attrs and ins.attrs['input'] not in inputs:
                    raise ValueError('preparation reads an undeclared input')
                effects(ins.body)
                if ins.result is not None and ins.op in ADDRESS_OPERATIONS:
                    roots[ins.result.name] = set().union(*(roots.get(v.name, set()) for v in ins.args))
                if ins.op in ADDRESS_ARGUMENT:
                    destinations = roots.get(ins.args[ADDRESS_ARGUMENT[ins.op]].name, set())
                    if ins.op not in {'pack_store', 'pack_store4', 'pack_copy4bytes', 'pack_store16bytes',
                                      'pack_store8halfs', 'arm_workspace_store_i32', 'arm_f64_panel_store'}:
                        raise ValueError('preparation must not depend on workspace contents')
                    if destinations != {region.buffer}:
                        raise ValueError('preparation writes outside its declared allocation')
                    writes.update(destinations)
        effects(block)
        if region.size and writes != {region.buffer}:
            raise ValueError('preparation does not write its declared allocation')
    if covered != set(range(len(program.setup))):
        raise ValueError('setup contains undeclared preparation instructions')
    setup_defs = _definitions(program.setup)
    if _reads(program.body) & setup_defs:
        raise ValueError('computation captures setup SSA values instead of prepared storage')
    roots = {name: {base} for name, base, _, _ in program.workspace_references}

    def computation(block):
        for ins in block:
            computation(ins.body)
            if ins.result is not None and ins.op in ADDRESS_OPERATIONS:
                roots[ins.result.name] = set().union(*(roots.get(v.name, set()) for v in ins.args))
            if ins.op in ADDRESS_ARGUMENT and ('store' in ins.op or ins.op == 'pack_copy4bytes'):
                destinations = roots.get(ins.args[ADDRESS_ARGUMENT[ins.op]].name, set())
                if not destinations or destinations & buffers:
                    raise ValueError('computation writes shared preparation storage')
    computation(program.body)


def _binding_identity(task, operand):
    """Resolve task-local names to original input views and exact slice domains."""
    bindings = {binding.name: binding for binding in task.bindings}
    graph = Kernel('operand', operand)
    resolved = []
    for node in graph.inputs:
        binding = bindings[node.attr('name')]
        resolved.append(dict(view=Kernel('source', binding.view).to_dict(include_sources=False),
                             axis=binding.axis, start=binding.start, stop=binding.stop))
    # Kernel serialization retains task input names, which can differ because of
    # unrelated epilogue operands. Canonicalize only these local names.
    data = graph.to_dict(include_sources=False)
    for node in data['nodes']:
        if node['op'] == 'input':
            original = node['attrs']['name']
            node['attrs']['name'] = 'operand_' + str(next(
                i for i, source in enumerate(graph.inputs) if source.attr('name') == original))
    return dict(view=data, bindings=resolved)


@dataclass(frozen=True)
class SharedPreparationPlan:
    _json: str

    def to_dict(self):
        return json.loads(self._json)


def _compact_private_allocations(allocations, cursor):
    """Preserve overlapping physical intervals and alignment when removing holes."""
    components = []
    for base, size, _ in sorted(allocations):
        if not size:
            continue
        stop = base + size
        if components and base < components[-1][1]:
            components[-1][1] = max(components[-1][1], stop)
            components[-1][2].append(base)
        else:
            components.append([base, stop, [base]])
    mapping = {}
    for start, stop, bases in components:
        offset = (cursor + 63) // 64 * 64 + start % 64
        for base in bases:
            mapping[base] = offset + base - start
        cursor = (offset + stop - start + 63) // 64 * 64
    return mapping, cursor


def plan_preparations(partition, programs):
    """Group exact producers and lay out shared preparation/private scratch.

    All groups are written anew before their consumers on every launch. Different
    inputs are never merged based on equal contents, dtype or allocation size.
    Direct/no-pack guards remain inside their producer; consumers keep the same
    guards, so uninitialized conditional storage is not read.
    """
    programs = tuple(programs)
    if len(programs) != len(partition.tasks):
        raise ValueError('one lowered program per task required')
    groups, private, cursor, baseline = {}, [], 0, 0
    validated = set()
    align = lambda value: (value + 63) // 64 * 64
    for task_index, (task, program) in enumerate(zip(partition.tasks, programs)):
        if program.kernel.digest != common_subexpressions(task.kernel).digest:
            raise ValueError('lowered program does not match its partition task')
        # Lowering can share one program across many tasks; its checks are task-independent.
        if id(program) not in validated:
            validate_preparations(program)
            validated.add(id(program))
        baseline += align(program.workspace_bytes)
        prepared = {region.buffer for region in program.preparations}
        for region_index, region in enumerate(program.preparations):
            identity = dict(source=_binding_identity(task, region.operand), layout=dict(region.layout),
                            size=region.size)
            key = json.dumps(identity, sort_keys=True, separators=(',', ':'))
            if key not in groups:
                groups[key] = dict(identity=identity, consumers=[], size=region.size)
            groups[key]['consumers'].append(dict(task=task_index, region=region_index, buffer=region.buffer))
        for offset, size, pinned in program.allocations:
            if offset not in prepared and size:
                private.append(dict(task=task_index, buffer=offset, size=size, pinned=pinned))
    shared = []
    for key, group in groups.items():
        group.update(id=hashlib.sha256(key.encode()).hexdigest(), offset=cursor,
                     producer=group['consumers'][0], shared=len(group['consumers']) > 1)
        shared.append(group)
        cursor += align(group['size'])
    # Reused allocations can overlap partially or share a base. Preserve their
    # relative addresses within each physical interval instead of splitting them.
    for task_index in range(len(programs)):
        items = [p for p in private if p['task'] == task_index]
        mapping, cursor = _compact_private_allocations(
            [(p['buffer'], p['size'], p['pinned']) for p in items], cursor)
        for item in items:
            item['offset'] = mapping[item['buffer']]
    data = dict(version=1, kind='per-launch-shared-preparation', execution_enabled=False,
                kernel_digest=partition.kernel.digest, partition=partition.to_dict(),
                preparations=shared, private_allocations=private,
                workspace_bytes=cursor, original_workspace_bytes=baseline,
                stages=('prepare', 'compute'), lifetime='one-launch',
                deduplicated_storage_bytes=sum(g['size'] * (len(g['consumers']) - 1) for g in shared))
    return SharedPreparationPlan(json.dumps(data, sort_keys=True, separators=(',', ':')))
