"""Create an independent C tuning experiment on an allocated LX2 compute node."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shlex
import shutil

from aks import Kernel, Schedule, input_tensor
from aks.runtime import Compiler
from aks.target import Target


def create_experiment(destination, *, compiler=None, engine='sme'):
    if platform.system() != 'Linux' or platform.machine().lower() not in {'aarch64', 'arm64'}:
        raise RuntimeError('create and build this experiment natively on LX2 Linux')
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError('use a new experiment directory: ' + str(destination))
    compiler = compiler or Compiler()
    target = Target.host()
    a = input_tensor('a', (17, 19))
    b = input_tensor('b', (19, 35))
    bias = input_tensor('bias', (35,))
    graph = Kernel('editable_projection', ((a @ b + bias).relu(),))
    if engine == 'sve':
        target.require('sve')
        tile = (1, 2 * (target.sve_bits // 32), 1)
    elif engine == 'sme':
        target.require('sme')
        tile = (target.sme_bits // 32, 2 * (target.sme_bits // 32), 32)
    else:
        tile = (16, 32, 32)
    artifact = compiler.compile(graph, backend='c', target=target,
                                schedule=Schedule(matrix_engine=engine, tile=tile))
    saved = artifact.metadata
    metadata = saved['metadata']
    if tuple(item.attr('name') for item in graph.inputs) != ('a', 'b', 'bias'):
        raise RuntimeError('example consumer input order no longer matches the graph')
    source = artifact.library.with_name('kernel.c')
    if hashlib.sha256(source.read_bytes()).hexdigest() != metadata['source_sha256']:
        raise RuntimeError('generated source does not match its artifact')
    destination.mkdir(parents=True)
    original = destination / 'original'
    original.mkdir()
    for filename in ('kernel.c', 'kernel.so', 'artifact.json'):
        shutil.copyfile(artifact.library.with_name(filename), original / filename)
    shutil.copyfile(source, destination / 'kernel.c')
    examples = Path(__file__).resolve().parent
    shutil.copyfile(examples / 'editable_c_consumer.c', destination / 'consumer.c')
    (destination / 'include' / 'aks').mkdir(parents=True)
    shutil.copyfile(examples.parent / 'include' / 'aks' / 'kernel.h',
                    destination / 'include' / 'aks' / 'kernel.h')
    requirements = metadata.get('target') or {}
    features = requirements.get('features', [])
    definitions = [f'-DEXPECTED_WORKSPACE={artifact.workspace_bytes}ULL',
                   f'-DEXPECTED_SVE_BITS={requirements.get("sve_bits", 0)}',
                   f'-DEXPECTED_SME_BITS={requirements.get("sme_bits", 0)}',
                   f'-DNEED_SVE={int("sve" in features)}',
                   f'-DNEED_SVE2={int("sve2" in features)}',
                   f'-DNEED_SME={int("sme" in features)}']
    cc = [compiler.identity['compiler'], *compiler.toolchain.flags]
    commands = [cc + metadata['flags'] + ['-x', 'c', 'kernel.c', '-lm', '-o', 'kernel.so'],
                cc + ['-O2', '-std=c11', '-Iinclude', *definitions,
                      'consumer.c', '-ldl', '-lm', '-o', 'verify']]
    script = '#!/bin/sh\nset -eu\ncd -- "$(dirname -- "$0")"\n'
    script += '\n'.join(shlex.join(command) for command in commands) + '\n'
    (destination / 'build.sh').write_text(script, encoding='utf-8')
    record = {'kind': 'independent-trusted-c-experiment', 'engine': engine,
              'original_cache_library': str(artifact.library),
              'original_source_sha256': metadata['source_sha256'],
              'original_library_sha256': saved['library_sha256'],
              'workspace_bytes': artifact.workspace_bytes,
              'input_shapes': [[17, 19], [19, 35], [35]],
              'input_element_strides': [[19, -1], [38, 1], [1]],
              'output_shape': [17, 35], 'commands': commands,
              'target': target.to_dict()}
    (destination / 'experiment.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--engine', choices=('scalar', 'sve', 'sme'), default='sme')
    args = parser.parse_args()
    create_experiment(args.destination, engine=args.engine)
    print('Edit kernel.c, then run on the same LX2 target:')
    print('sh ' + shlex.quote(str(args.destination / 'build.sh')))
    print(shlex.quote(str(args.destination / 'verify')) + ' ' + shlex.quote(str(args.destination / 'kernel.so')))


if __name__ == '__main__':
    main()
