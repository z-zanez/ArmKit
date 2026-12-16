"""Internal C deployment for metadata-guarded parallel execution plans."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from .bundle import _elf, _json
from .native_deployment import deployment_spec, emit_deployment
from .plan_choice import _integer
from .alias_choice import AliasChoice, parse_selector
from .plan_choice_bundle import ChoiceBundle
from .runtime import file_hash


def choice_spec(bundle):
    if not isinstance(bundle, ChoiceBundle): bundle = ChoiceBundle(bundle)
    if _json(bundle._path('choice.json')) != bundle.manifest:
        raise ValueError('choice manifest changed after inspection')
    bundle._validate()
    plans = [deployment_spec(branch) for branch in bundle.branches]
    owner = max(range(len(plans)), key=lambda i: plans[i]['workers'])
    # All branches use one pool; configure its vector state for every branch.
    for field in ('sve_bytes', 'sme_bytes'):
        widths = {p[field] for p in plans if p[field]}
        if len(widths) > 1: raise ValueError('choice vector lengths differ')
        plans[owner][field] = next(iter(widths), 0)
    for field in ('hwcap', 'hwcap2'):
        combined = 0
        for plan in plans:
            combined |= plan[field]
        plans[owner][field] = combined
    header = Path(__file__).parent / 'native/pool.h'
    if bundle.workers and any(branch.manifest['files']['include/aks/pool.h'] != file_hash(header) for branch in bundle.branches):
        raise ValueError('choice pool header differs from installed runtime')
    return dict(format='aks-native-choice', version=1, owner=owner, plans=plans,
        selector=bundle.selector.to_dict(), branches=bundle.manifest['branches'],
        workers=bundle.workers, workspace_bytes=bundle.workspace_bytes,
        files=dict(bundle.manifest['files'], **{'choice.json': file_hash(bundle._path('choice.json'))}))


def emit_choice(spec):
    if spec.get('format') != 'aks-native-choice' or type(spec.get('version')) is not int or spec['version'] != 1:
        raise ValueError('invalid native choice format')
    selector = parse_selector(spec['selector'])
    plans = spec['plans']
    owner = spec['owner']
    if (type(owner) is not int or not 0 <= owner < len(plans)
            or len(plans) != selector.fallback+1 or len(spec['branches']) != len(plans)):
        raise ValueError('invalid native choice branch contract')
    _integer(spec['workers'], 0, (1 << 31)-1, 'choice workers')
    _integer(spec['workspace_bytes'], 0, (1 << 63)-1, 'choice workspace')
    if (spec['workers'] != max(p['workers'] for p in plans) or plans[owner]['workers'] != spec['workers']
            or spec['workspace_bytes'] != max(p['workspace'] for p in plans)
            or spec['branches'] != ['plans/'+str(i) for i in range(len(plans))]
            or any(p['inputs'] != plans[owner]['inputs'] or p['outputs'] != plans[owner]['outputs'] for p in plans)
            or selector.input_ranks != tuple(len(t['shape']) for t in plans[owner]['inputs'])):
        raise ValueError('inconsistent native choice contracts')
    if (type(selector) is not AliasChoice and selector.output_ranks
            and selector.output_ranks != tuple(len(t['shape']) for t in plans[owner]['outputs'])):
        raise ValueError('native choice output ranks differ')
    symbols = ['aks_exported_plan' if i == owner else 'aks_choice_plan_'+str(i) for i in range(len(plans))]
    lines = ['#include "choice_internal.h"', selector.emit_c('aks_native_stride_choice')]
    lines.extend(emit_deployment(plan, name=name) for plan, name in zip(plans, symbols))
    lines.append('static const aks_deployment_spec *const choice_plans[] = {'+
                 ','.join('&'+name for name in symbols)+'};')
    lines.append('static const char *const choice_paths[] = {'+
                 ','.join(json.dumps(name) for name in spec['branches'])+'};')
    lines.append('static const aks_file_spec choice_files[] = {'+
                 ','.join('{'+json.dumps(name)+','+json.dumps(value)+'}' for name,value in sorted(spec['files'].items()))+'};')
    base = plans[owner]
    if type(selector) is AliasChoice:
        if selector.output_index >= len(base['outputs']):
            raise ValueError('alias output index differs from native choice')
        if (base['inputs'][selector.input_index] != base['outputs'][selector.output_index]
                or not all(plan['inplace'] for plan in plans)):
            raise ValueError('alias choice requires in-place-compatible native plans')
        selector_pointer = '&aks_native_stride_choice_strides,&aks_native_stride_choice'
    else:
        selector_pointer = '&aks_native_stride_choice,nullptr'
    lines.append('const aks_choice_spec aks_exported_choice_plan = {'+
        f'{{1,{len(plans)},{len(base["inputs"])},{len(base["outputs"])},{spec["workers"]},'
        f'{spec["workspace_bytes"]}ULL}},'+f'{owner},{len(spec["files"])},'+
        'choice_plans,choice_paths,choice_files,' + selector_pointer + '};')
    return '\n'.join(lines)+'\n'


def export_native_choice(bundle, destination, *, compiler):
    if not isinstance(bundle, ChoiceBundle): bundle = ChoiceBundle(bundle)
    spec = choice_spec(bundle)
    source = emit_choice(spec)
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    native = Path(__file__).parent / 'native'
    with tempfile.TemporaryDirectory(prefix='.aks-native-choice-', dir=destination.parent) as temporary:
        root = Path(temporary) / 'choice'
        root.mkdir()
        for name, expected in spec['files'].items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(bundle._path(name), target)
            if file_hash(target) != expected: raise ValueError('choice changed while copying')
        runtime, include = root / 'runtime', root / 'include/aks'
        runtime.mkdir()
        include.mkdir(parents=True, exist_ok=True)
        headers = ('choice.h', 'choice_internal.h', 'alias_choice.h', 'deployment.h', 'deployment_internal.h', 'pool.h')
        for name in headers: shutil.copyfile(native / name, include / name)
        for name in ('choice.cpp', 'deployment.cpp'): shutil.copyfile(native / name, runtime / name)
        (runtime / 'choice_plan.cpp').write_text(source, encoding='utf-8', newline='\n')
        (runtime / 'choice_plan.json').write_text(json.dumps(spec, indent=2)+'\n', encoding='utf-8', newline='\n')
        product = runtime / 'choice.so'
        command = [compiler.identity['compiler'], *compiler.toolchain.flags, '-std=c++17', '-O3', '-shared', '-fPIC',
            '-pthread', '-I'+str(include), str(runtime / 'choice.cpp'), str(runtime / 'choice_plan.cpp'),
            '-lstdc++', '-ldl', '-lcrypto', '-o', str(product)]
        if os.environ.get('AKS_GCC_ROOT'):
            command.append('-Wl,-rpath,'+str(Path(os.environ['AKS_GCC_ROOT']) / 'lib64'))
        outcome = subprocess.run(command, capture_output=True, text=True, timeout=120)
        if outcome.returncode: raise RuntimeError('native choice build failed: '+outcome.stderr)
        if _elf(product) != bundle.branches[0].manifest['platform']:
            raise ValueError('choice compiler target differs from bundle')
        ChoiceBundle(root)
        bundle._validate()
        files = ['runtime/'+name for name in ('choice.so', 'choice.cpp', 'deployment.cpp', 'choice_plan.cpp', 'choice_plan.json')]
        files += ['include/aks/'+name for name in headers]
        manifest = dict(format='aks-native-choice-adapter', version=1, library='runtime/choice.so',
            compiler=compiler.identity, command=command, dependencies=['libstdc++', 'libdl', 'libcrypto'],
            files={name: file_hash(root / name) for name in files}, choice_manifest_sha256=file_hash(root / 'choice.json'))
        (root / 'native.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8', newline='\n')
        if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
        os.rename(root, destination)
    return destination
