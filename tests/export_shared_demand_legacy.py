"""Executed under the frozen previous wheel, not the current implementation."""
import argparse
from pathlib import Path

import numpy as np

from aks import Kernel, Schedule, input_tensor, plan_composition, export_program
from aks.runtime import Compiler
from aks.pool import NativePool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    compiler = Compiler()
    with NativePool(2, compiler=compiler, placement='single-numa') as pool:
        for kind in ('plain', 'matrix'):
            x, bias = input_tensor('x', (9, 15)), input_tensor('bias', (15,))
            value = (x + bias) * (x + .125)
            left, right = value[:4, 1::2], value[5:, 1::2]
            outputs = ((left @ input_tensor('b', (7, 13)), right @ input_tensor('c', (7, 13)))
                       if kind == 'matrix' else (left+.25, right-.25))
            graph = Kernel('legacy_demand_'+kind, outputs)
            values = {n.attr('name'):np.arange(np.prod(n.shape), dtype='f4').reshape(n.shape)/256
                      for n in graph.inputs}
            result = tuple(np.empty(n.shape, n.dtype.numpy_name) for n in graph.outputs)
            plan = plan_composition(graph, compiler=compiler, target=pool.target, backend=args.backend,
                workers=2, matrix_schedule=Schedule(matrix_engine='sme', tile=(16, 64, 32), output_layout='strided'),
                vector_schedule=Schedule(matrix_engine='sve', tile=(1, 32, 1), output_layout='strided'))
            call = plan.build(compiler, pool=pool).prepare(**values, outputs=result)
            expected = tuple(a.copy() for a in call())
            bindings = dict(values, **{'out'+str(i):v for i,v in enumerate(result)})
            export_program(call.graph, args.output/kind, bindings=bindings)
            np.savez(args.output/(kind+'.npz'), **bindings, **{'expected'+str(i):v for i,v in enumerate(expected)})


if __name__ == '__main__': main()
