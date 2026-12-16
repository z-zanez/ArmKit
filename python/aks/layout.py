"""Read-only tensor and lowered-workspace layout diagnostics.

Offsets describe virtual storage relative to the view or workspace origin.
They are not physical addresses, cache traffic, register placement or timings.
"""

import json
import math
import textwrap
from xml.etree import ElementTree as ET

import numpy as np


def _limit(value):
    if type(value) is not int or not 1 <= value <= 1024:
        raise ValueError('max_entries must be an integer in [1, 1024]')
    return value


def inspect_tensor_layout(array, *, start=0, max_entries=128):
    """Inspect ndarray metadata without reading, copying or retaining its data.

    The preview follows logical C order, including negative and zero strides.
    The full span and sufficient non-overlap proof do not enumerate the tensor.
    A preview without collisions is not itself a full non-overlap proof.
    """
    if not isinstance(array, np.ndarray):
        raise TypeError('layout inspection requires a NumPy ndarray view')
    _limit(max_entries)
    shape, strides = tuple(array.shape), tuple(array.strides)
    count = math.prod(shape)
    if type(start) is not int or not 0 <= start <= count:
        raise ValueError('start must be a logical element index in [0, size]')
    itemsize = array.itemsize
    if itemsize <= 0:
        raise ValueError('layout inspection requires a positive element size')
    low = sum(min(0, (n - 1) * s) for n, s in zip(shape, strides)) if count else 0
    high = sum(max(0, (n - 1) * s) for n, s in zip(shape, strides)) + itemsize if count else 0
    entries = []
    for linear in range(start, min(count, start + max_entries)):
        remaining, indices = linear, []
        for extent in reversed(shape):
            remaining, index = divmod(remaining, extent)
            indices.append(index)
        indices.reverse()
        offset = sum(i * s for i, s in zip(indices, strides))
        entries.append(dict(index=indices, linear=linear, offset=offset, size=itemsize))
    span, disjoint = itemsize, True
    for stride, extent in sorted((abs(s), n) for n, s in zip(shape, strides) if n > 1):
        if stride < span:
            disjoint = False
            break
        span += (extent - 1) * stride
    offsets = sorted(entry['offset'] for entry in entries)
    collision = any(b < a + itemsize for a, b in zip(offsets, offsets[1:]))
    broadcast = any(s == 0 and n > 1 for n, s in zip(shape, strides))
    overlap = ('disjoint' if not count or disjoint else
               'overlapping' if collision or broadcast else 'not-proven')
    return dict(version=1, kind='tensor-layout', shape=list(shape), strides=list(strides),
                dtype=str(array.dtype), itemsize=itemsize, logical_elements=count,
                logical_bytes=count * itemsize, span_bytes=high - low,
                offset_range=[low, high], overlap=overlap,
                aligned=bool(array.flags.aligned), writable=bool(array.flags.writeable),
                entries=entries, start=start, truncated=start != 0 or len(entries) < count,
                measured=False)


def inspect_workspace_layout(program):
    """Read final lowering allocations, preserving identities across reuse.

    Inspect each lowered task separately for a parallel launch. This report
    neither invents temporal lifetimes from interference edges nor assigns
    anonymous allocations to tensor names that lowering did not preserve.
    """
    from .lowering import LoopProgram
    from .packed_streams import inspect_packed_streams
    if not isinstance(program, LoopProgram):
        raise TypeError('workspace inspection requires a lowered LoopProgram')
    plan = program.workspace_plan
    if plan is not None:
        rows = [dict(row) for row in plan['allocations']]
        expected = [(row['offset'], row['size'], row['pinned']) for row in rows]
        if expected != list(program.allocations) or plan['allocated_bytes'] != program.workspace_bytes:
            raise ValueError('workspace plan does not match final lowering allocations')
    else:
        rows = [dict(base=offset, offset=offset, size=size, pinned=pinned, accessed=None)
                for offset, size, pinned in program.allocations]
    for index, row in enumerate(rows):
        row['id'] = index
        if any(type(row[key]) is not int or row[key] < 0 for key in ('base', 'offset', 'size')):
            raise ValueError('invalid workspace allocation')
        # Eliminated buffers retain their original size but consume no storage.
        if row['accessed'] is not False and row['offset'] + row['size'] > program.workspace_bytes:
            raise ValueError('workspace allocation exceeds final capacity')
        row['preparations'] = [dict(shape=list(region.operand.shape),
                                    dtype=region.operand.dtype.value, layout=dict(region.layout))
                               for region in program.preparations
                               if region.buffer == row['offset'] and region.size == row['size']
                               and row['pinned']]
    return dict(version=1, kind='workspace-layout', kernel=program.kernel.name,
                engine=program.schedule.matrix_engine, allocated_bytes=program.workspace_bytes,
                original_bytes=plan['original_bytes'] if plan else program.workspace_bytes,
                policy=plan.get('policy', 'interference-reuse') if plan else 'distinct',
                allocations=rows, interference=[list(edge) for edge in plan['interference']] if plan else None,
                measured=False, temporal_lifetimes=False,
                packed_streams=inspect_packed_streams(program))


_NS = 'http://www.w3.org/2000/svg'
_COLORS = ('#a6c9e8', '#f2c590', '#a8d5bd', '#d6b8de', '#edaaa9', '#bbced4')


def _element(parent, tag, text=None, **attributes):
    node = ET.SubElement(parent, tag, {key.replace('_', '-'): str(value) for key, value in attributes.items()})
    if text is not None:
        node.text = str(text)
    return node


def _number(value):
    return str(value) if len(str(value)) <= 12 else f'{value:.4e}'


def layout_svg(report, *, max_entries=128):
    """Render an inspector report as standalone, script-free SVG.

    Data remains exact in XML tooltips and embedded JSON metadata. The visual
    preview is bounded; JSON is the full allocation report, not a screenshot.
    """
    _limit(max_entries)
    if report.get('version') != 1 or report.get('kind') not in ('tensor-layout', 'workspace-layout'):
        raise ValueError('unsupported layout report')
    tensor = report['kind'] == 'tensor-layout'
    records = report['entries'] if tensor else report['allocations']
    shown = records[:max_entries]
    rows = (len(shown) + 7) // 8 if tensor else len(shown)
    height = 170 + max(1, rows) * (70 if tensor else 36)
    root = ET.Element('svg', dict(xmlns=_NS, width='1100', height=str(height),
                                 viewBox=f'0 0 1100 {height}', role='img',
                                 **{'aria-labelledby': 'layout-title layout-description'}))
    title = 'Tensor storage layout' if tensor else 'Lowered workspace layout'
    _element(root, 'title', title, id='layout-title')
    _element(root, 'desc', 'Byte offsets, not physical placement or execution time.', id='layout-description')
    _element(root, 'metadata', json.dumps(report, sort_keys=True))
    _element(root, 'rect', width=1100, height=height, fill='white')
    group = _element(root, 'g', font_family='monospace', font_size=12, fill='#20252b')
    _element(group, 'text', title, x=24, y=32, font_size=20, font_weight='bold')
    if tensor:
        summary = (f"{report['dtype']} | shape {report['shape']} | byte strides {report['strides']} | "
                   f"overlap: {report['overlap']}")
        detail = (f"Logical bytes {_number(report['logical_bytes'])}; span {_number(report['span_bytes'])}; "
                  'offsets relative to view origin. Cells follow logical C order.')
    else:
        summary = (f"{report['engine']} | {report['policy']} | "
                   f"workspace {_number(report['original_bytes'])} -> {_number(report['allocated_bytes'])} bytes")
        detail = 'Bars use one byte-address scale. Shared ranges do not imply simultaneous liveness.'
    # Long shapes/strides wrap instead of shrinking all text in a large report.
    summary_lines = textwrap.wrap(summary, width=140) or ['']
    extra = max(0, len(summary_lines) - 1) * 18
    height += extra
    root.set('height', str(height))
    root.set('viewBox', f'0 0 1100 {height}')
    root.find('rect').set('height', str(height))
    for index, line in enumerate(summary_lines):
        _element(group, 'text', line, x=24, y=56 + index * 18)
    _element(group, 'text', detail, x=24, y=80 + extra)
    if tensor:
        for index, entry in enumerate(shown):
            x, y = 24 + (index % 8) * 132, 100 + extra + (index // 8) * 70
            cell = _element(group, 'g')
            _element(cell, 'title', json.dumps(entry, sort_keys=True))
            color = _COLORS[(entry['offset'] // report['itemsize']) % len(_COLORS)]
            _element(cell, 'rect', x=x, y=y, width=122, height=58, rx=3, fill=color, stroke='#53616d')
            _element(cell, 'text', f"#{_number(entry['linear'])}", x=x + 7, y=y + 21)
            _element(cell, 'text', f"B {_number(entry['offset'])}", x=x + 7, y=y + 43)
    else:
        capacity = max(1, report['allocated_bytes'])
        _element(group, 'text', 'Allocation', x=24, y=104 + extra)
        _element(group, 'text', 'Storage byte offset', x=225, y=104 + extra)
        _element(group, 'text', 'Offset / size (bytes)', x=860, y=104 + extra)
        for index, entry in enumerate(shown):
            y = 118 + extra + index * 36
            row = _element(group, 'g')
            _element(row, 'title', json.dumps(entry, sort_keys=True))
            label = f"#{entry['id']}" + (' packed' if entry['preparations'] else ' pinned' if entry['pinned'] else '')
            inactive = entry['accessed'] is False
            _element(row, 'text', label + (' unused' if inactive else ''), x=24, y=y + 17)
            _element(row, 'rect', x=225, y=y, width=600, height=24, fill='#f3f5f7')
            if not inactive and entry['size']:
                x = 225 + 600 * entry['offset'] / capacity
                width = 600 * entry['size'] / capacity
                _element(row, 'rect', x=x, y=y, width=width, height=24,
                         fill=_COLORS[index % len(_COLORS)], stroke='#53616d', stroke_width=.5)
            _element(row, 'text', f"{_number(entry['offset'])} / {_number(entry['size'])}", x=860, y=y + 17)
    omitted = len(records) > len(shown) or (tensor and report['truncated'])
    footer = 'Preview truncated; exact entries are in report metadata.' if omitted else 'All entries shown.'
    if tensor and report['truncated']:
        footer = 'Tensor preview only; use start/max_entries to inspect another logical range.'
    if not shown:
        _element(group, 'text', 'No entries in this range.', x=24, y=130 + extra)
    _element(group, 'text', footer, x=24, y=height - 20)
    return ET.tostring(root, encoding='unicode') + '\n'
