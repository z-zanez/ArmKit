"""Counted-loop coordinate proofs preserve traces and reject unsafe arithmetic."""
from copy import deepcopy
from dataclasses import replace
import random
import unittest
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from aks import Kernel, Schedule, input_tensor
from aks.integer_coordinates import simplify_coordinates
from aks.lowering import Instruction, Lowerer, Value


def fixture(height=71, width=16):
    driver = Lowerer(Kernel('coordinate_proof', input_tensor('x', (1,))), Schedule())
    body, nested = [], []
    a, b = Value('a', 'i32'), Value('b', 'i32')
    lo, hi = (driver.emit(body, 'cast', 'i64', v) for v in (a, b))
    zero, end = driver.const(body, 0), driver.const(body, height)
    def choose(op, x, y):
        test = driver.emit(body, op, 'bool', x, y)
        return driver.emit(body, 'select', 'i64', test, x, y)
    lo = choose('gt', lo, zero)
    lo = choose('lt', lo, end)
    hi = choose('lt', hi, end)
    hi = choose('gt', hi, lo)
    count = driver.emit(body, 'sub', 'i64', hi, lo)
    iv = driver.value('i64')
    row = driver.emit(nested, 'add', 'i64', lo, iv)
    flat = driver.emit(nested, 'mul', 'i64', row, driver.const(nested, width))
    quotient = driver.emit(nested, 'idiv', 'i64', flat, driver.const(nested, width))
    remainder = driver.emit(nested, 'rem', 'i64', quotient, driver.const(nested, height))
    nested.append(Instruction('observe', args=(remainder,)))
    body.append(Instruction('for', attrs={'iv': iv, 'extent': count}, body=nested))
    return body, a, b


def execute(block, initial):
    values, observed = dict(initial), []
    def visit(instructions):
        for ins in instructions:
            args = [values[a] for a in ins.args]
            if ins.op == 'for':
                extent = ins.attrs['extent']
                if isinstance(extent, Value):
                    extent = values[extent]
                for i in range(max(0, extent)):
                    values[ins.attrs['iv']] = i
                    visit(ins.body)
            elif ins.op == 'observe':
                observed.append(tuple(args))
            else:
                operations = {'cast': lambda a: a, 'add': lambda a,b: a+b,
                              'sub': lambda a,b: a-b, 'mul': lambda a,b: a*b,
                              'lt': lambda a,b: a<b, 'gt': lambda a,b: a>b,
                              'select': lambda c,a,b: a if c else b,
                              'idiv': lambda a,b: (abs(a)//abs(b)) * (-1 if (a<0) != (b<0) else 1)}
                if ins.op == 'constant':
                    value = ins.attrs['value']
                elif ins.op == 'rem':
                    value = args[0] - operations['idiv'](*args)*args[1]
                else:
                    value = operations[ins.op](*args)
                if ins.result.dtype == 'i64':
                    value = (value + 2**63) % 2**64 - 2**63
                values[ins.result] = value
    visit(block)
    return observed


def count(block, operation):
    return sum((ins.op == operation) + count(ins.body, operation) for ins in block)


class CoordinateTests(unittest.TestCase):
    def test_dynamic_clamps_and_correlated_bounds(self):
        rng = random.Random(3491)
        for height in (1, 7, 33, 71, 129):
            for width in (1, 3, 16, 31):
                body, a, b = fixture(height, width)
                original = deepcopy(body)
                reduced = simplify_coordinates(body)
                self.assertEqual(count(reduced, 'rem'), 0)
                self.assertEqual(body, original)
                self.assertEqual(simplify_coordinates(reduced), reduced)
                for low, high in [(-2**31, 2**31-1), (2**31-1, -2**31), (0, 0),
                                  (height, height), *[(rng.randrange(-10, height+10),
                                  rng.randrange(-10, height+10)) for _ in range(50)]]:
                    inputs = {a: low, b: high}
                    self.assertEqual(execute(body, inputs), execute(reduced, inputs))

    def test_signed_overflow_unknown_and_workspace_are_opaque(self):
        driver = Lowerer(Kernel('unsafe', input_tensor('x', (1,))), Schedule())
        for kind in ('negative', 'overflow', 'unknown', 'workspace'):
            body = []
            if kind == 'negative':
                numerator = driver.const(body, -3)
            elif kind == 'overflow':
                value = driver.const(body, 2**63-1)
                numerator = driver.emit(body, 'add', 'i64', value, driver.const(body, 3))
            elif kind == 'workspace':
                numerator = driver.emit(body, 'constant', 'i64', value=0,
                                        _workspace_base=0, _workspace_unit=1, _workspace_addend=0)
            else:
                numerator = Value('external', 'i64')
            divisor = driver.const(body, 7)
            driver.emit(body, 'rem', 'i64', numerator, divisor)
            driver.emit(body, 'idiv', 'i64', numerator, divisor)
            self.assertEqual(simplify_coordinates(body), body)

    def test_setup_and_branch_positions_are_unchanged(self):
        body, _, _ = fixture()
        split = len(body)-1
        reduced = simplify_coordinates(body[split:], body[:split])
        self.assertEqual(len(reduced), 1)
        self.assertEqual(count(reduced, 'rem'), 0)
        branch = Instruction('if_values', attrs={'then_count': len(body)}, body=body+deepcopy(body))
        reduced = simplify_coordinates([branch])[0]
        self.assertEqual(reduced.attrs, branch.attrs)
        self.assertEqual(len(reduced.body), len(branch.body))
        self.assertEqual(count(reduced.body, 'rem'), 0)


@unittest.skipUnless(os.environ.get('AKS_NATIVE_TESTS') == '1', 'allocated Arm worker')
class NativeCoordinateTests(unittest.TestCase):
    def test_clamped_private_updates_against_preceding_lowering(self):
        from aks.runtime import Compiler
        from aks.testing import guarded_empty
        from test_active_rows import recurrence
        compiler = Compiler(cache_dir=Path(os.environ['AKS_TEST_ARTIFACTS'])/'coordinates')
        for height, width in ((36, 33), (65, 65)):
            kernel = recurrence(height, width, True, cross_column=True)
            for backend in ('c', 'llvm'):
                schedule = replace(Schedule(**compiler.plan(kernel, backend=backend)['schedule']),
                                   output_layout='strided')
                current = compiler.build(kernel, backend=backend, schedule=schedule)
                with patch('aks.integer_coordinates.simplify_coordinates', side_effect=lambda body, setup=(): body):
                    previous = compiler.build(kernel, backend=backend, schedule=schedule)
                outputs = [guarded_empty((height, width), 'f4') for _ in range(2)]
                scratch = [guarded_empty((e.workspace_bytes,), 'u1') for e in (previous, current)]
                arrays = dict(x=np.linspace(-.5, 1., height*width, dtype='f4').reshape(height,width)[:,::-1],
                              rho=np.full((height,width), 2., 'f4'),
                              low=np.zeros(width,'i4'), high=np.full(width,height,'i4'),
                              steps=np.array(3,'i4'))
                inputs = {name: value.copy() for name, value in arrays.items()}
                calls = [e.prepare(**arrays, outputs=(out.array[:,::-1],), workspace=ws.array)
                         for e,out,ws in zip((previous,current),outputs,scratch)]
                for low, high in ((-2**31,2**31-1), (2**31-1,-2**31), (0,0), (1,height-1)):
                    arrays['low'][...] = low
                    arrays['high'][...] = high
                    for steps in (0,1,3):
                        arrays['steps'][...] = steps
                        np.testing.assert_array_equal(calls[0]()[0].view('u4'), calls[1]()[0].view('u4'))
                        for guard in (*outputs,*scratch):
                            guard.check()
                for name in ('x','rho'):
                    np.testing.assert_array_equal(arrays[name].view('u4'),inputs[name].view('u4'))


if __name__ == '__main__':
    unittest.main()
