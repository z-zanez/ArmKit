"""Bounded explanations of static SSA liveness, not dynamic register traffic."""

from collections import Counter


def register_bank(value):
    if value.dtype.startswith('vpred'):
        return 'predicate'
    if value.dtype.startswith('v') or value.dtype in {'f16', 'bf16', 'f32', 'f64'}:
        return 'simd'
    return 'integer'


class LifetimeSamples:
    def __init__(self, block, limit=65536):
        self.limit = limit
        self.weight = 0
        self.complete = True
        self.sites = {}
        self.live = {}
        self.definitions = {}

        def visit(items, path=()):
            if len(path) > 64 or len(self.sites) + len(items) > 20000:
                self.complete = False
                return
            for index, instruction in enumerate(items):
                location = (*path, index)
                self.sites[id(instruction)] = (location, instruction.op)
                if instruction.result is not None:
                    self.definitions[instruction.result] = location
                visit(instruction.body, location)

        visit(block)

    def record(self, instruction, values):
        if not self.complete or id(instruction) not in self.sites:
            return
        key = id(instruction)
        previous = self.live.get(key, frozenset())
        merged = previous | values
        added = len(merged) - len(previous)
        if self.weight + added > self.limit:
            self.complete = False
            return
        self.live[key] = merged
        self.weight += added

    def report(self):
        if not self.complete:
            return dict(status='unknown', reason='lifetime explanation budget',
                        scope='static-instruction-entry-boundaries', execution_weighted=False)
        counts, positions, banks = Counter(), {}, {}
        hotspots = {bank: [] for bank in ('simd', 'predicate', 'integer')}
        for key, values in self.live.items():
            location, operation = self.sites[key]
            bank_counts = dict.fromkeys(hotspots, 0)
            for value in values:
                counts[value] += 1
                first, last = positions.get(value, (location, location))
                positions[value] = min(first, location), max(last, location)
                if value not in banks:
                    banks[value] = register_bank(value)
                bank_counts[banks[value]] += 1
            for bank, rows in hotspots.items():
                count = bank_counts[bank]
                if not count:
                    continue
                rows.append((-count, location, key))
                rows.sort()
                del rows[3:]
        lifetimes = {}
        for bank, rows in hotspots.items():
            selected = sorted((value for value in counts if banks[value] == bank),
                              key=lambda value: (-counts[value], value.name, value.dtype))[:16]
            lifetimes[bank] = [dict(name=value.name, dtype=value.dtype,
                live_boundaries=counts[value], definition=list(self.definitions[value])
                    if value in self.definitions else None,
                first_boundary=list(positions[value][0]), last_boundary=list(positions[value][1]))
                for value in selected]
            rendered = []
            for negative_count, location, key in rows:
                members = sorted((value for value in self.live[key] if banks[value] == bank),
                                 key=lambda value: (value.name, value.dtype))
                rendered.append(dict(path=list(location), operation=self.sites[key][1],
                    count=-negative_count,
                    values=[dict(name=value.name, dtype=value.dtype) for value in members[:16]],
                    values_truncated=len(members) > 16))
            hotspots[bank] = rendered
        return dict(status='known', scope='static-instruction-entry-boundaries',
                    execution_weighted=False, sampled_boundaries=len(self.live),
                    hotspots=hotspots, longest_lived=lifetimes)
