"""Installed-package workflow checks, not a performance or release certificate."""

import argparse
from dataclasses import dataclass
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from .assertions import KernelAssertionError
from .frontend import kernel
from .ir import Kernel, input_tensor
from .target import Target
from .source_memory import Buffer, buffer_input, load_block, store_block
from .grid_context import grid_scope, program_id


_GRID_CASE = 'masked-block-grid'


def _block_grid(source: Buffer, destination: Buffer):
    origin = (program_id(0) * 3, program_id(1) * 8)
    values = load_block(source, origin, (3, 8))
    store_block(destination, origin, values * 2 + 1)
    return values.sum(1).sum(0)


def _grid_shape(metadata):
    rows, columns = metadata['source'].shape
    return ((rows + 2) // 3, (columns + 7) // 8)


def _grid_inputs():
    source = np.arange(7 * 19, dtype='f4').reshape(7, 19)
    return source, np.full_like(source, -1)


def _check_grid(actual, source, destination):
    expected = np.array([[source[i:i+3, j:j+8].sum()
                          for j in range(0, 19, 8)] for i in range(0, 7, 3)], 'f4')
    _compare(actual, expected)
    np.testing.assert_array_equal(destination, source * 2 + 1)


def _grid_portable():
    with grid_scope((3, 3)):
        graph = kernel(_block_grid).trace(buffer_input('source', (7, 19)),
                                           buffer_input('destination', (7, 19)))
    for candidate in (graph, Kernel.from_json(graph.to_json())):
        source, destination = _grid_inputs()
        for _ in range(2):
            original = source.copy()
            totals = np.empty((3, 3), 'f4')
            for i, j in np.ndindex(totals.shape):
                result = candidate.interpret(source=source, destination=destination,
                    _aks_grid_id_0=np.array(i, 'i4'), _aks_grid_id_1=np.array(j, 'i4'))
                totals[i, j] = result[0]
            np.testing.assert_array_equal(source, original)
            _check_grid(totals, source, destination)
            source += 1
            destination.fill(-1)


def _grid_replay(function, source, destination):
    for _ in range(2):
        original = source.copy()
        _check_grid(function(), source, destination)
        np.testing.assert_array_equal(source, original)
        source += 1
        destination.fill(-1)


def _normalize(x, epsilon):
    assert epsilon > 0, 'epsilon must be positive'
    mean_square = (x * x).sum(1, keepdims=True) / x.shape[1]
    return x / (mean_square + epsilon).sqrt()


def _strided(x, start, stop, step):
    total = 0.
    count = 0
    for i in range(start, stop, step):
        if 0 <= i < x.shape[0]:
            total += x.gather(i)
            count += 1
    return total, count


def _project(x, left, right, bias):
    hidden = ((x + 1) @ left + bias).relu()
    return hidden @ right, [hidden.sum(1), hidden]


def _indexed(x, indices):
    selected = x.gather(indices)
    return selected, selected.cumsum(0), selected.sum(0)


def _strided_reference(x, start, stop, step):
    values = [x[i] for i in range(int(start), int(stop), int(step)) if 0 <= i < len(x)]
    total = np.float32(0)
    for value in values:
        total = np.float32(total + value)
    return total, np.int32(len(values))


def _project_reference(x, left, right, bias):
    hidden = np.maximum((x + 1) @ left + bias, 0)
    return hidden @ right, [hidden.sum(1), hidden]


@dataclass(frozen=True)
class _Case:
    name: str
    source: object
    reference: object
    inputs: tuple
    replay: tuple
    invalid: tuple | None = None
    error: str | None = None


def _cases():
    x = np.arange(35, dtype='f4').reshape(5, 7) / 35
    left = np.arange(77, dtype='f4').reshape(7, 11) / 77 - .5
    right = np.arange(33, dtype='f4').reshape(11, 3) / 33 - .5
    bias = np.linspace(-.2, .2, 11, dtype='f4')
    indices = np.array([6, 0, 3, 3, 1], 'i4')
    scalar = lambda value: np.array(value, 'i4')
    return (
        _Case('checked-normalization', _normalize,
              lambda x, epsilon: x / np.sqrt(np.mean(x*x, axis=1, keepdims=True) + epsilon),
              (x.copy(), np.array(.001, 'f4')), (x.copy() * .5, np.array(.01, 'f4')),
              (x.copy(), np.array(0., 'f4')), 'epsilon must be positive'),
        _Case('runtime-range', _strided, _strided_reference,
              (x.ravel().copy(), scalar(-2), scalar(39), scalar(3)),
              (x.ravel().copy() * .5, scalar(36), scalar(-5), scalar(-4)),
              (x.ravel().copy(), scalar(0), scalar(0), scalar(0)), 'step must not be zero'),
        _Case('matrix-composition', _project, _project_reference,
              (x.copy(), left.copy(), right.copy(), bias.copy()),
              (x.copy() * .5, left.copy(), right.copy(), bias.copy())),
        _Case('indexed-scan', _indexed, lambda x, i: (x[i], np.cumsum(x[i]), x[i].sum()),
              (x.ravel().copy(), indices.copy()),
              (x.ravel().copy() * .5, indices[::-1].copy())),
    )


def _leaves(value):
    if isinstance(value, (tuple, list)):
        return tuple(leaf for child in value for leaf in _leaves(child))
    return (value,)


def _compare(actual, expected, *, structure=True):
    if structure and isinstance(expected, (tuple, list)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            raise AssertionError('result structure differs from source return structure')
        for left, right in zip(actual, expected):
            _compare(left, right)
        return
    actual, expected = _leaves(actual), _leaves(expected)
    if len(actual) != len(expected):
        raise AssertionError('result count differs')
    for left, right in zip(actual, expected):
        left, right = np.asarray(left), np.asarray(right)
        if left.shape != right.shape or left.dtype != right.dtype:
            raise AssertionError(f'result type differs: {left.shape}/{left.dtype} != {right.shape}/{right.dtype}')
        if right.dtype.kind in 'biu':
            np.testing.assert_array_equal(left, right)
        else:
            np.testing.assert_allclose(left, right, rtol=3e-5, atol=3e-6)


def _trace(case):
    from .jit import _NUMPY_TYPES
    names = tuple(inspect.signature(case.source).parameters)
    tensors = tuple(input_tensor(name, value.shape, _NUMPY_TYPES[value.dtype.name])
                    for name, value in zip(names, case.inputs))
    return kernel(case.source).trace(*tensors)


def _portable(case):
    names = tuple(inspect.signature(case.source).parameters)
    graph = _trace(case)
    for candidate in (graph, Kernel.from_json(graph.to_json())):
        for values in (case.inputs, case.replay):
            bindings = dict(zip(names, values))
            _compare(candidate.interpret(**{n.attr('name'): bindings[n.attr('name')] for n in candidate.inputs}),
                     case.reference(*values), structure=False)
        if case.invalid is not None:
            try:
                candidate.interpret(**dict(zip(names, case.invalid)))
            except KernelAssertionError as error:
                if case.error not in str(error):
                    raise AssertionError('wrong assertion diagnostic') from error
            else:
                raise AssertionError('invalid inputs did not fail')


def _identity():
    directory = Path(__file__).resolve().parent
    files = {path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(directory.rglob('*'))
             if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc'}
    return dict(directory=str(directory), files=files,
                sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())


def _consume(directory, name, expected_identity):
    from .function_bundle import load_function
    if _identity()['sha256'] != expected_identity:
        raise RuntimeError('consumer imported a different package implementation')
    # A fresh process must load exported artifacts, never rebuild through a compiler.
    with patch('aks.runtime.Compiler.__init__', side_effect=AssertionError('consumer requested a compiler')):
        with load_function(directory) as function:
            if name == _GRID_CASE:
                source, destination = _grid_inputs()
                with function.prepare(source, destination) as call:
                    _grid_replay(call, source, destination)
            else:
                case = next(case for case in _cases() if case.name == name)
                for values in (case.inputs, case.replay):
                    _compare(function(*values), case.reference(*values))
    print('AKS_COMPILER_FREE_CONSUMER_PASS', name, expected_identity)


def _native(case, backend, directory, compiler, identity):
    from .jit import jit
    values = tuple(value.copy() for value in case.inputs)
    with jit(case.source, compiler=compiler, backend=backend) as function:
        _compare(function(*values), case.reference(*values))
        with function.prepare(*values) as call:
            _compare(call(), case.reference(*values))
            if case.invalid is not None:
                for target, source in zip(values, case.invalid):
                    np.copyto(target, source)
                try:
                    call()
                except KernelAssertionError as error:
                    if case.error not in str(error):
                        raise AssertionError('wrong native assertion diagnostic') from error
                else:
                    raise AssertionError('invalid native inputs did not fail')
            for target, source in zip(values, case.replay):
                np.copyto(target, source)
            _compare(call(), case.reference(*values))
            bundle = directory / 'bundle'
            call.export(bundle)
    _run_consumer(bundle, case.name, directory, identity)


def _native_grid(backend, directory, compiler, identity):
    from .jit import jit
    source, destination = _grid_inputs()
    with jit(_block_grid, compiler=compiler, backend=backend) as function:
        entry = function[_grid_shape]
        _check_grid(entry(source, destination), source, destination)
        destination.fill(-1)
        with entry.prepare(source, destination) as call:
            _grid_replay(call, source, destination)
            bundle = call.export(directory / 'bundle')
    _run_consumer(bundle, _GRID_CASE, directory, identity)


def _run_consumer(bundle, name, directory, identity):
    environment = dict(os.environ, AKS_CC=str(directory / 'compiler-disabled'), PYTHONDONTWRITEBYTECODE='1')
    # Preserve optional dependency paths, but pin the implementation in the child.
    environment['PYTHONPATH'] = str(Path(__file__).resolve().parent.parent) + os.pathsep + environment.get('PYTHONPATH', '')
    command = [sys.executable, '-m', 'aks.selftest', str(bundle), name, identity]
    with (directory / 'consumer.log').open('x', encoding='utf-8') as log:
        result = subprocess.run(command, cwd=directory, env=environment, stdout=log,
                                stderr=subprocess.STDOUT, timeout=120)
    if result.returncode:
        raise RuntimeError(f'compiler-free consumer failed with status {result.returncode}; see consumer.log')
    marker = f'AKS_COMPILER_FREE_CONSUMER_PASS {name} {identity}'
    if marker not in (directory / 'consumer.log').read_text(encoding='utf-8'):
        raise RuntimeError('compiler-free consumer completion marker missing')


def run_checks(output, *, native=False):
    """Run independent NumPy checks; native mode additionally requires Linux SVE/SME."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    identity = _identity()
    report = dict(schema=1, scope='installed-developer-workflows', mode='native' if native else 'portable',
                  status='running', release_accepted=False, performance_qualified=False,
                  package=identity, checks=[])

    def record(name, operation):
        try:
            operation()
        except Exception as error:
            report['checks'].append(dict(name=name, status='failed', error=f'{type(error).__name__}: {error}'))
        else:
            report['checks'].append(dict(name=name, status='passed'))

    for case in _cases():
        record('portable/' + case.name, lambda case=case: _portable(case))
    record('portable/' + _GRID_CASE, _grid_portable)
    if native:
        try:
            target = Target.host()
            report['target'] = target.to_dict()
            if target.triple != 'aarch64-linux-gnu':
                raise ValueError('native workflow checks require Linux AArch64')
            target.require('sve', 'sme', 'sme-f32f32')
            if target.sve_bits is None or target.sme_bits is None:
                raise ValueError('native workflow checks require verified SVE and SME vector lengths')
        except Exception as error:
            report['checks'].append(dict(name='native/target', status='blocked', error=str(error)))
        else:
            from .runtime import Compiler
            try:
                compiler = Compiler(cache_dir=output / 'cache')
                report['toolchain'] = compiler.identity
            except Exception as error:
                report['checks'].append(dict(name='native/toolchain', status='failed', error=str(error)))
            else:
                for backend in ('llvm', 'c'):
                    for case in _cases():
                        directory = output / backend / case.name
                        directory.mkdir(parents=True)
                        record(backend + '/' + case.name,
                               lambda: _native(case, backend, directory, compiler, identity['sha256']))
                    directory = output / backend / _GRID_CASE
                    directory.mkdir(parents=True)
                    record(backend + '/' + _GRID_CASE,
                           lambda: _native_grid(backend, directory, compiler, identity['sha256']))
    else:
        report['checks'].append(dict(name='native', status='not_requested'))
    report['package_unchanged'] = _identity() == identity
    statuses = {check['status'] for check in report['checks']}
    report['status'] = ('failed' if 'failed' in statuses or not report['package_unchanged']
                        else 'blocked' if 'blocked' in statuses else 'passed')
    with (output / 'report.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Internal compiler-free self-check consumer')
    parser.add_argument('directory', type=Path)
    parser.add_argument('case', choices=(*[case.name for case in _cases()], _GRID_CASE))
    parser.add_argument('identity')
    arguments = parser.parse_args()
    _consume(arguments.directory, arguments.case, arguments.identity)
