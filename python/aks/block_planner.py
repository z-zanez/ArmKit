"""Plan Arm block representations, lifetimes and bounded execution resources."""
from dataclasses import dataclass, replace
import math

from .block_ir import MATRICES, VIEWS, build, build_region, walk
from .block_policy import DEFAULT_POLICY


@dataclass(frozen=True)
class ArmResources:
    sve_bytes: int
    streaming_bytes: int
    za_bytes: int
    vector_registers: int = 32
    predicate_registers: int = 16

    @classmethod
    def from_target(cls, target):
        sve, sme = (target.sve_bits or 0) // 8, (target.sme_bits or 0) // 8
        return cls(sve, sme, sme * sme)


@dataclass(frozen=True)
class Lifetime:
    value: int
    first: int
    last: int
    bytes: int
    representation: str
    ownership: str


@dataclass(frozen=True)
class MatrixChoice:
    value: int
    tile: tuple
    pipeline_depth: int
    operand_vectors: int
    za_bytes: int
    padded_operations: int
    operand_bytes: int
    export_bytes: int


@dataclass(frozen=True)
class RegionPlan:
    region: object
    order: tuple
    lifetimes: tuple
    matrices: tuple
    peak_bytes: int

    def to_dict(self):
        return dict(identity=self.region.identity, kind=self.region.kind,
            order=list(self.order), peak_bytes=self.peak_bytes,
            lifetimes=[vars(v) for v in self.lifetimes],
            matrices=[{**vars(v), 'tile': list(v.tile)} for v in self.matrices],
            carried=[vars(e) for e in self.region.carried])

    def matrix_for(self, node):
        for choice in self.matrices:
            if self.region.values[choice.value].node is node:
                return choice
        return None


@dataclass(frozen=True)
class BlockPlan:
    kernel: object
    resources: ArmResources
    regions: tuple
    policy: object
    layout: str

    def to_dict(self):
        return dict(version=1, policy=self.policy.to_dict(), layout=self.layout,
                    resources=vars(self.resources), regions=[r.to_dict() for r in self.regions])


def _order(region):
    """Prefer releasing completed blocks; preserve ordering of all visible effects."""
    values = region.values
    dependencies = [set(v.inputs) for v in values]
    previous, segment = None, []
    for value in values:
        if previous is not None:
            dependencies[value.identity].add(previous)
        if value.effect not in {'pure', 'token'}:
            dependencies[value.identity].update(segment)
            previous = value.identity
            segment = []
        else:
            segment.append(value.identity)
    successors = [set() for _ in values]
    for child, parents in enumerate(dependencies):
        for parent in parents:
            successors[parent].add(child)
    pending = [len(d) for d in dependencies]
    remaining = [len(v.users) for v in values]
    ready = {i for i, degree in enumerate(pending) if degree == 0}
    result = []
    while ready:
        def rank(i):
            v = values[i]
            released = sum(values[a].bytes for a in set(v.inputs)
                           if remaining[a] == 1 and not values[a].external and not values[a].output)
            allocated = 0 if v.external or v.operation in VIEWS else v.bytes
            return allocated - released, i
        selected = min(ready, key=rank)
        ready.remove(selected)
        result.append(selected)
        for parent in set(values[selected].inputs):
            remaining[parent] -= 1
        for child in successors[selected]:
            pending[child] -= 1
            if pending[child] == 0:
                ready.add(child)
    if len(result) != len(values):
        raise ValueError('cyclic same-iteration block dependencies')
    return tuple(result)


def _matrix_choices(region, resources, schedule, policy, *, automatic=True):
    if schedule.matrix_engine != 'sme':
        return ()
    choices = []
    for value in region.values:
        node = value.node
        if value.operation not in MATRICES or len(value.shape) < 2 or not resources.streaming_bytes:
            continue
        dtype = node.args[0].dtype.value
        scalar = 8 if dtype == 'f64' else 4
        lanes = resources.streaming_bytes // scalar
        m, n, k = *node.shape[-2:], node.args[0].shape[-1]
        group = {'i8': 4, 'f16': 2, 'bf16': 2}.get(dtype, 1)
        itemsize = {'i8': 1, 'f16': 2, 'bf16': 2, 'f64': 8}.get(dtype, 4)
        candidates = []
        # The shape comes from one ZA array, including element-width aliases.
        for rows in range(1, resources.za_bytes // (lanes * lanes * scalar) + 1):
            for columns in range(1, resources.za_bytes // (rows * lanes * lanes * scalar) + 1):
                if value.operation == 'block_scaled_matmul':
                    if rows != 1:
                        continue
                    if schedule.pair_scale_groups and columns > 2:
                        continue
                bm, bn = rows * lanes, columns * lanes
                mt, nt = (m + bm - 1) // bm, (n + bn - 1) // bn
                padded = 2 * mt * bm * nt * bn * k
                traffic = mt * nt * (bm + bn) * k * itemsize
                exports = mt * bm * nt * bn * scalar
                # Conversion/consumer traffic participates before choosing a tile.
                vector_users = sum(region.values[u].engine == 'vector' for u in value.users)
                pressure = rows + columns
                score = (padded, traffic + exports * (1 + vector_users), pressure, bm, bn)
                candidates.append((score, (bm, bn, schedule.tile[2]), pressure, padded, traffic, exports))
        _, tile, pressure, padded, traffic, exports = min(candidates)
        if not automatic:
            tile = schedule.tile
            pressure = (tile[0] + tile[1]) // lanes
            mt, nt = (m + tile[0] - 1) // tile[0], (n + tile[1] - 1) // tile[1]
            padded = 2 * mt * tile[0] * nt * tile[1] * k
            traffic = mt * nt * (tile[0] + tile[1]) * k * itemsize
            exports = mt * tile[0] * nt * tile[1] * scalar
        available = max(1, (resources.vector_registers - 12) // max(1, pressure))
        requested = 3 if policy.pipeline == 'auto' else policy.pipeline
        depth = min(requested, available, max(1, k // (4 * group)))
        minimum_k = 16 * group if dtype in {'f16', 'bf16'} else 4 * tile[2]
        if (dtype in {'f32', 'f64'} or policy.reuse == 'none'
                or tile[2] % (4 * group) or k < minimum_k):
            depth = 1
        if not automatic:
            depth = schedule.load_ahead + 1 if schedule.k_pipeline else 1
        batch = math.prod(node.shape[:-2])
        choices.append(MatrixChoice(value.identity, tile, depth, pressure * depth,
            tile[0] * tile[1] * scalar, padded * batch, traffic * batch, exports * batch))
    return tuple(choices)


def plan_region(region, resources, schedule, policy=DEFAULT_POLICY, *, automatic=True):
    order = _order(region)
    positions = {v: i for i, v in enumerate(order)}
    lifetimes = []
    for value in region.values:
        first = positions[value.identity]
        last = max((positions[u] for u in value.users), default=first)
        if value.output:
            last = len(order)
        representation = ('reference' if value.operation == 'buffer_input' else
                          'view' if value.operation in VIEWS else 'logical')
        ownership = 'caller' if value.external else 'program'
        size = 0 if value.external or representation == 'view' else value.bytes
        lifetimes.append(Lifetime(value.identity, first, last, size, representation, ownership))
    # An alias keeps its backing value alive through every transitive consumer.
    for identity in reversed(order):
        value = region.values[identity]
        if value.operation in VIEWS:
            for parent in value.inputs:
                lifetimes[parent] = replace(lifetimes[parent],
                    last=max(lifetimes[parent].last, lifetimes[identity].last))
    changes = [0] * (len(order) + 2)
    for lifetime in lifetimes:
        changes[lifetime.first] += lifetime.bytes
        changes[lifetime.last + 1] -= lifetime.bytes
    peak = live = 0
    for change in changes:
        live += change
        peak = max(peak, live)
    return RegionPlan(region, order, tuple(lifetimes),
                      _matrix_choices(region, resources, schedule, policy, automatic=automatic), peak)


def plan(kernel, schedule, target, policy=DEFAULT_POLICY, *, orient=True, automatic=True):
    layout = 'logical'
    if orient:
        from .reduction_layout import orient_reduction_planes
        oriented = orient_reduction_planes(kernel)
        if oriented is not kernel:
            kernel, layout = oriented, 'consumer-oriented'
    resources = ArmResources.from_target(target)
    graph = build(kernel)
    return BlockPlan(kernel, resources,
                     tuple(plan_region(r, resources, schedule, policy, automatic=automatic)
                           for r in walk(graph)), policy, layout)


def plan_nodes(nodes, outputs, resources, schedule, policy=DEFAULT_POLICY, *, automatic=True):
    return plan_region(build_region(nodes, outputs), resources, schedule, policy, automatic=automatic)


def rank_matrix_schedules(kernel, schedules, target):
    """Rank legal backend candidates with the same per-stage dataflow cost model."""
    resources, graph = ArmResources.from_target(target), build(kernel)
    ranked = []
    for index, schedule in enumerate(schedules):
        choices = [choice for region in walk(graph)
                   for choice in _matrix_choices(region, resources, schedule, DEFAULT_POLICY, automatic=False)]
        ranked.append(((sum(c.padded_operations for c in choices),
                        sum(c.operand_bytes + c.export_bytes for c in choices), index), index))
    return tuple(index for _, index in sorted(ranked))


def resident_states(region, resources, policy, condition=None):
    """Allocate recurrence and temporary ZA tiles under one shared byte budget."""
    if policy.reuse == 'none' or not resources.streaming_bytes:
        return None
    from .block_ir import effect
    if any(effect(node) in {'write', 'assert', 'region'} for node in region.nodes):
        return None
    from .region_accumulators import plan as accumulator_plan
    result = accumulator_plan(region, resources.streaming_bytes // 4, condition)
    if result is None:
        return None
    tiles = {tile for entry in result.entries for tile in (*entry.tiles, *entry.partials)}
    tile_bytes = (resources.streaming_bytes // 4) ** 2 * 4
    if len(tiles) * tile_bytes > resources.za_bytes:
        raise ValueError('loop-carried matrix states exceed ZA capacity')
    return result


@dataclass(frozen=True)
class StorageChoices:
    packed_reads: dict
    fp32_panels: dict
    panel_widths: dict


def storage_choices(nodes, outputs, available, schedule_for, policy, *, region_for=None, converted_reads=False):
    """Choose read representations using the schedules of all their consumers."""
    from .packed_reads import read_layouts
    from .fp32_panel_reads import plan as panel_plan
    if policy.reuse == 'none':
        return StorageChoices({}, {}, {})
    nodes = tuple(node for node in nodes if node not in available)
    all_reads = read_layouts(nodes, outputs,
                             dtypes={'f32', 'i8', 'f16', 'bf16'},
                             region_for=region_for, converted=converted_reads)
    packed = {read: choice for read, choice in all_reads.items()
              if read.dtype.value in {'i8', 'f16', 'bf16'}
              or converted_reads and read.dtype.value == 'f32'}
    panels, widths = {}, {}
    for read, demand in all_reads.items():
        if read.dtype.value != 'f32':
            continue
        consumers = [node for node in nodes if node.op in {'matmul', 'batched_matmul'}
                     and node.args[1] in demand.operands]
        if not consumers:
            continue
        schedules = [schedule_for(node) for node in consumers]
        tile = (max(s.tile[0] for s in schedules), min(s.tile[1] for s in schedules),
                max(s.tile[2] for s in schedules))
        candidate = panel_plan(nodes, outputs, tile)
        if read in candidate:
            panels[read], widths[read] = candidate[read], tile[1]
    return StorageChoices(packed, panels, widths)


def region_schedule(choice, schedule):
    """Translate a planned matrix stage into the existing instruction generator."""
    if choice is None:
        return schedule
    pipeline = choice.pipeline_depth > 1
    return replace(schedule, tile=choice.tile, k_pipeline=pipeline,
                   reduction_unroll=4 if pipeline else 1,
                   load_ahead=choice.pipeline_depth - 1 if pipeline else 0)
