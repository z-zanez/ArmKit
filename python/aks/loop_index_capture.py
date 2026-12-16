"""Keep static index generators visible inside counted loop regions."""

from dataclasses import replace

from .ir import Kernel


def restore_indices(loop, region):
    captures = loop.args[1 + loop.attr('state_count'):]
    generators = {}
    for i, source in enumerate(captures):
        while source.op == 'after' and source.args[0].op == 'constant':
            source = source.args[1]
        if source.op == 'arange':
            generators[f'capture_{i}'] = source
    if not generators:
        return region
    replacements = {p: replace(generators[p.attr('name')], source=p.source)
                    for p in region.inputs if p.attr('name') in generators}
    if not replacements:
        return region
    for node in region.nodes:
        if node not in replacements and any(arg in replacements for arg in node.args):
            replacements[node] = replace(node, args=tuple(replacements.get(a, a) for a in node.args))
    return Kernel(region.name, tuple(replacements.get(n, n) for n in region.outputs),
                  locations=region.locations)
