"""Source locations survive serialization and identify errors in helper calls."""

import json

from aks import Kernel, Schedule, Target, format_diagnostic, input_tensor, kernel
from aks.arm import lower_sve
from aks.partition import partition


@kernel
def fixed_view(x):
    return x.reshape(3, 5)


@kernel
def choose_view(x, flag):
    if flag:
        return fixed_view(x)
    return fixed_view(x) + 1


@kernel
def half_tanh(x):
    return x.tanh()


@kernel
def ordered_prefix(x):
    return x.cumsum(0)


def main():
    symbolic = choose_view.trace(input_tensor('x', ('M', 'N')), input_tensor('flag', (), 'bool'))
    symbolic = Kernel.from_json(symbolic.to_json())
    values = input_tensor('x', (3, 19))
    half_values = input_tensor('x', (3, 19), 'f16')
    target = Target('aarch64-linux-gnu', features=('sve',), sve_bits=512)
    cases = (
        ('specialization', 'reshape', 'fixed_view', ValueError,
         lambda: symbolic.specialize({'M': 2, 'N': 7})),
        ('lowering', 'tanh', 'half_tanh', NotImplementedError,
         lambda: lower_sve(half_tanh.trace(half_values), Schedule(matrix_engine='sve', tile=(1, 16, 1)), target)),
        ('partitioning', 'cumsum', 'ordered_prefix', NotImplementedError,
         lambda: partition(ordered_prefix.trace(values), Schedule(threads=2))),
    )
    reports = []
    for phase, operation, function, error_type, run in cases:
        try:
            run()
        except error_type as error:
            diagnostic = error.aks_diagnostic
            span = diagnostic.locations[-1]
            assert (diagnostic.phase, diagnostic.operation, span.function) == (phase, operation, function)
            assert span.filename == __file__ and span.line > 0 and span.column > 0
            print('EXPECTED_DIAGNOSTIC', format_diagnostic(error))
            reports.append(dict(phase=phase, operation=operation, function=function,
                                line=span.line, column=span.column))
        else:
            raise AssertionError('expected diagnostic was not raised')
    print('SOURCE_DIAGNOSTICS_PASS', json.dumps(reports))


if __name__ == '__main__': main()
