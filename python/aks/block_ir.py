"""Versioned block dataflow, before workspace addresses and instructions exist."""
from dataclasses import dataclass
import math

from .control_flow import regions


REGIONS = frozenset({'loop_result', 'while_result', 'conditional_result'})
MATRICES = frozenset({'matmul', 'batched_matmul', 'block_scaled_matmul'})
REDUCTIONS = frozenset({'sum', 'max', 'min', 'argmax', 'argmin', 'reduce'})
VIEWS = frozenset({'reshape', 'transpose', 'broadcast_to', 'index', 'after'})
LEAVES = frozenset({'input', 'buffer_input', 'constant', 'constant_table', 'arange'})


def storage_bytes(node):
    if any(type(n) is not int for n in node.shape):
        raise ValueError('block planning requires specialized dimensions')
    width = {'bool': 1, 'u8': 1, 'i8': 1, 'f16': 2, 'bf16': 2,
             'i32': 4, 'f32': 4, 'f64': 8}[node.dtype.value]
    return math.prod(node.shape) * width


def effect(node):
    if node.op in {'memory_read', 'memory_load'}:
        return 'read'
    if node.op in {'assertion', 'bounds_check', 'shape_guard'}:
        return 'assert'
    if node.op in REGIONS:
        return 'region'
    if node.op in {'memory_token', 'memory_anchor'}:
        return 'token'
    if node.op.startswith(('memory_', 'atomic_')):
        return 'write'
    return 'pure'


def engine(node):
    if node.op in MATRICES:
        return 'matrix'
    if node.op in REGIONS:
        return 'control'
    if node.op in LEAVES or node.op in VIEWS:
        return 'view'
    if node.op.startswith('memory_') or node.op.startswith('atomic_'):
        return 'memory'
    return 'vector' if node.shape else 'scalar'


@dataclass(frozen=True)
class BlockValue:
    identity: int
    operation: str
    shape: tuple
    dtype: str
    inputs: tuple
    users: tuple
    bytes: int
    effect: str
    engine: str
    external: bool
    output: bool
    node: object

    def to_dict(self):
        return {key: getattr(self, key) for key in (
            'identity', 'operation', 'shape', 'dtype', 'inputs', 'users',
            'bytes', 'effect', 'engine', 'external', 'output')}


@dataclass(frozen=True)
class StateEdge:
    parameter: int
    producer: int
    distance: int = 1


@dataclass(frozen=True)
class BlockRegion:
    identity: str
    kind: str
    values: tuple
    outputs: tuple
    children: tuple
    carried: tuple

    def to_dict(self):
        return dict(identity=self.identity, kind=self.kind,
                    values=[v.to_dict() for v in self.values], outputs=self.outputs,
                    children=[r.to_dict() for r in self.children],
                    carried=[dict(parameter=e.parameter, producer=e.producer,
                                  distance=e.distance) for e in self.carried])


def build_region(nodes, outputs, *, identity='root', kind='function'):
    """Each memory-read result is a snapshot version, never its source buffer."""
    nodes, outputs = tuple(nodes), tuple(outputs)
    present = set(nodes)
    external = tuple(dict.fromkeys((*[a for n in nodes for a in n.args if a not in present],
                                    *[n for n in outputs if n not in present])))
    ordered = (*external, *nodes)
    ids = {n: i for i, n in enumerate(ordered)}
    if len(ids) != len(ordered):
        raise ValueError('block region contains duplicate definitions')
    users = {n: [] for n in ordered}
    for node in nodes:
        for argument in dict.fromkeys(node.args):
            if ids[argument] >= ids[node]:
                raise ValueError('block region must be in dependency order')
            users[argument].append(ids[node])
    out = set(outputs)
    values = tuple(BlockValue(i, n.op, n.shape, n.dtype.value,
        () if n in external else tuple(ids[a] for a in n.args), tuple(users[n]),
        storage_bytes(n), effect(n), engine(n), n in external or n.op in LEAVES,
        n in out, n) for i, n in enumerate(ordered))
    children, seen = [], set()
    for node in nodes:
        if node.op not in REGIONS:
            continue
        key = (node.op, node.args, tuple((k, v) for k, v in node.attrs if k != 'output_index'))
        if key in seen:
            continue
        seen.add(key)
        for field, child in regions(node):
            children.append(build_region(child.nodes, child.outputs,
                identity=f'{identity}/{ids[node]}:{field}',
                kind=node.op if field == 'body' else field))
    carried = []
    if kind in {'loop_result', 'while_result'}:
        for value in values:
            if value.node.op != 'input':
                continue
            name = value.node.attr('name')
            if name.startswith('state_') and name[6:].isdigit():
                index = int(name[6:])
                if index < len(outputs):
                    carried.append(StateEdge(value.identity, ids[outputs[index]]))
    return BlockRegion(identity, kind, values, tuple(ids[n] for n in outputs),
                       tuple(children), tuple(carried))


def build(kernel):
    return build_region(kernel.nodes, kernel.outputs)


def walk(region):
    yield region
    for child in region.children:
        yield from walk(child)
