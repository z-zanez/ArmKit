"""Refine eligible full-K output groups using compile-time panel traffic."""
from dataclasses import replace


def refine_output_group(previous, shape, cache_bytes):
    if not previous.tile_group:
        return previous
    m, n, k = shape
    bm, bn, _ = previous.tile
    rows, columns = (m + bm - 1) // bm, (n + bn - 1) // bn
    budget = cache_bytes // 2

    def footprint(gm, gn):
        width, height = gm * bm, gn * bn
        return 8 * (k * height + width * k + width * height)

    def traffic(gm, gn):
        nr = (m + gm * bm - 1) // (gm * bm)
        nc = (n + gn * bn - 1) // (gn * bn)
        return 8 * k * (m * nc + n * nr)

    choices = []
    for gm in range(2, rows + 1):
        width = gm * bm
        gn = min(columns, (budget // 8 - k * width) // (k + width) // bn)
        if gn < 2:
            break
        choices.append((traffic(gm, gn), footprint(gm, gn), abs(width - gn * bn), gm, gn))
    if not choices:
        return previous
    cost, _, _, gm, gn = min(choices)
    if cost >= traffic(*previous.tile_group):
        return previous
    return replace(previous, tile_group=(gm, gn))
