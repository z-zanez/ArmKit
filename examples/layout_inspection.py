"""Generate portable tensor/workspace diagrams without a native compiler."""

import argparse
import json
from pathlib import Path

import numpy as np

from aks import Kernel, Schedule, Target, input_tensor
from aks.arm import lower_sme
from aks.layout import inspect_tensor_layout, inspect_workspace_layout, layout_svg
from aks.lowering import lower


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    x = input_tensor('x', (8, 32))
    graph = Kernel('scan_chain', ((x.cumsum(1) * .5).cumsum(1) * .25).cumsum(1))
    a, b = input_tensor('a', (17, 19), 'i8'), input_tensor('b', (19, 33), 'i8')
    # This describes an inspection target, not detected host capabilities.
    target = Target('aarch64-linux-gnu', features=('sve', 'sve2', 'sme', 'sme-i8i32'), sme_bits=512)
    packed = lower_sme(Kernel('int8_matmul', a @ b),
                       Schedule(matrix_engine='sme', workspace_reuse=True), target)
    reports = dict(
        tensor=inspect_tensor_layout(np.arange(64, dtype='f4').reshape(8, 8)[::-1, ::2]),
        workspace=inspect_workspace_layout(lower(graph, Schedule(workspace_reuse=True))),
        packed=inspect_workspace_layout(packed))
    for name, report in reports.items():
        (args.output / (name + '.json')).write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        (args.output / (name + '.svg')).write_text(layout_svg(report), encoding='utf-8')
    print(args.output)


if __name__ == '__main__': main()
