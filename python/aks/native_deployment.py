"""AOT C ABI adapter for validated serial, parallel and shared-stage bundles."""
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile

from .bundle import OperatorBundle, _elf
from .runtime import file_hash, permits_inplace
from .tensor_plan import affine_view, binding_view


DTYPES = {'f32': 1, 'f64': 2, 'f16': 3, 'bf16': 4, 'i8': 5, 'u8': 6, 'i32': 7, 'bool': 8}
CAPABILITIES = {'sve': (0, 22), 'sve2': (1, 1), 'sve-bf16': (1, 12), 'sme': (1, 23), 'sme2': (1, 37),
    'sme-i16i64': (1, 24), 'sme-f64f64': (1, 25), 'sme-i8i32': (1, 26),
    'sme-f16f32': (1, 27), 'sme-b16f32': (1, 28), 'sme-f32f32': (1, 29), 'sme-fa64': (1, 30)}


def deployment_spec(bundle, *, host_only=False):
    """Lower a checked bundle to address-independent native descriptors."""
    if not isinstance(bundle, OperatorBundle): bundle = OperatorBundle(bundle)
    bundle._validate()
    data, kernel = bundle.manifest, bundle.kernel
    parallel = data['kind'] == 'parallel'
    shared = data['version'] == 2
    names = tuple(n.attr('name') for n in kernel.inputs)
    contract = lambda n: dict(dtype=DTYPES[n.dtype.value], shape=list(n.shape))
    files = dict(data['files'], **{'manifest.json': file_hash(bundle.directory/'manifest.json')})
    if host_only:
        numerical = {entry['library'] for entry in data['libraries'].values()}
        files = {p: digest for p, digest in files.items()
                 if p in numerical or 'licenses' in Path(p).parts}
    paths = sorted(files)
    keys = sorted(data['libraries'])
    libraries = [dict(file=paths.index(data['libraries'][key]['library']),
        workspace=data['libraries'][key]['artifact']['metadata']['workspace_bytes']) for key in keys]
    caps, widths = [0, 0], {'sve_bits': 0, 'sme_bits': 0}
    for entry in data['libraries'].values():
        target = entry['artifact']['metadata'].get('target') or {}
        for feature in target.get('features', ()):
            if feature not in CAPABILITIES: raise ValueError('unsupported deployment capability: '+feature)
            word, bit = CAPABILITIES[feature]
            caps[word] |= 1 << bit
        for field in widths:
            bits = target.get(field) or 0
            if bits and widths[field] not in (0, bits): raise ValueError('inconsistent deployment vector lengths')
            widths[field] = bits or widths[field]
    policy = ('static', 'dynamic', 'caller').index(data['schedule']['task_policy']) if parallel else 2
    if shared:
        specs = bundle._shared_stages.producers + bundle._shared_stages.consumers
        ordered = data['shared_preparation']['producers'] + data['children']
        entries = [(bundle.plan.tasks[s.task], key, 0) for s, key in zip(specs, ordered)]
        stages = [dict(count=len(data['shared_preparation']['producers']), policy=policy),
                  dict(count=len(data['children']), policy=policy)]
    elif parallel:
        entries = list(zip(bundle.plan.tasks, data['children'], data['workspace_offsets']))
        stages = [dict(count=len(entries), policy=policy)]
    else:
        entries = [(None, data['children'][0], 0)]
        stages = [dict(count=1, policy=2)]
    tasks = []
    for task, key, offset in entries:
        child = bundle._kernels[key]
        if task is None:
            inputs = [affine_view(n, names) for n in child.inputs]
        else:
            bindings = {b.name: b for b in task.bindings}
            inputs = [binding_view(bindings[n.attr('name')], names) for n in child.inputs]
        outputs = []
        for index, node in enumerate(child.outputs):
            rank = len(kernel.outputs[index].shape)
            origin = [0]*rank
            if task is not None:
                if task.bounds: origin = [bounds[0] for bounds in task.bounds]
                else: origin[bundle.plan.axis] = task.start
            outputs.append(dict(root=index, shape=list(node.shape), origin=origin,
                strides=[[int(i==j) for j in range(rank)] for i in range(rank)]))
        tasks.append(dict(library=keys.index(key), inputs=inputs, outputs=outputs, workspace=offset,
                          abi=data['libraries'][key]['artifact']['metadata']['abi']))
    spec = dict(format='aks-native-deployment', version=1, machine={'aarch64':183,'x86_64':62}[data['platform']['machine']],
        inputs=[contract(n) for n in kernel.inputs], outputs=[contract(n) for n in kernel.outputs],
        workers=data['schedule']['threads'] if parallel else 0, workspace=data['workspace_bytes'],
        strided_outputs=(data['schedule'].get('output_layout')=='strided') if parallel else data['kernel_abi']==3,
        inplace=permits_inplace(kernel), hwcap=caps[0], hwcap2=caps[1],
        sve_bytes=widths['sve_bits']//8, sme_bytes=widths['sme_bits']//8,
        files=[dict(path=n, sha256=files[n]) for n in paths], libraries=libraries, tasks=tasks, stages=stages,
        pool_file=paths.index(data['pool']['library']) if parallel and not host_only else -1)
    from .access import input_accesses
    access = input_accesses(kernel)
    if any(r.reference for r in access):
        spec['input_access'] = [int(r.reference) | (int(r.read) << 1) | (int(r.write) << 2) for r in access]
    return spec


def emit_deployment(spec, *, name='aks_exported_plan'):
    """Emit immutable descriptors, not numerical kernels or bound addresses."""
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name): raise ValueError('invalid native plan symbol')
    lines = ['#include "deployment_internal.h"']
    def integer(n):
        if type(n) is not int or not -(1<<63) <= n < (1<<63): raise ValueError('deployment integer exceeds int64')
        return '(-9223372036854775807LL-1)' if n == -(1<<63) else str(n)+'LL'
    def array(kind, values):
        symbol = ('table_' if name=='aks_exported_plan' else name+'_table_')+str(len(lines))
        lines.append('static const '+kind+' '+symbol+'[] = {'+(','.join(values) if values else '{}')+'};')
        return symbol
    def numbers(values): return array('int64_t', [integer(n) for n in values])
    def contracts(values):
        return array('aks_tensor_contract', [f'{{{v["dtype"]},{len(v["shape"])},{numbers(v["shape"])}}}' for v in values])
    def views(values):
        return array('aks_view_spec', [f'{{{v["root"]},{len(v["shape"])},{numbers(v["shape"])},'
            f'{numbers(v["origin"])},{numbers([x for row in v["strides"] for x in row])}}}' for v in values])
    inputs, outputs = contracts(spec['inputs']), contracts(spec['outputs'])
    files = array('aks_file_spec', ['{'+json.dumps(f['path'])+','+json.dumps(f['sha256'])+'}' for f in spec['files']])
    libraries = array('aks_library_spec', [f'{{{v["file"]},{integer(v["workspace"])}}}' for v in spec['libraries']])
    tasks = array('aks_task_spec', [f'{{{t["library"]},{len(t["inputs"])},{len(t["outputs"])},{t["abi"]},'
        f'{views(t["inputs"])},{views(t["outputs"])},{integer(t["workspace"])}}}' for t in spec['tasks']])
    stages = array('aks_stage_spec', [f'{{{t["count"]},{t["policy"]}}}' for t in spec['stages']])
    access_suffix = ''
    if 'input_access' in spec:
        access = spec['input_access']
        if (len(access) != len(spec['inputs']) or any(type(v) is not int or v not in (1, 2, 3, 5, 7) for v in access)):
            raise ValueError('invalid deployment input access flags')
        access_suffix = ',' + array('uint8_t', [str(v) for v in access])
    if 'temporaries' in spec:
        temporaries = spec['temporaries']
        aliases = spec['output_aliases']
        if (len(aliases) != len(spec['outputs']) or any(type(a) is not int or not 0 <= a <= i
                or aliases[a] != a or spec['outputs'][a] != spec['outputs'][i] for i, a in enumerate(aliases))):
            raise ValueError('invalid composition output aliases')
        temp_table = array('aks_temporary_spec', ['{{'+f'{v["dtype"]},{len(v["shape"])},{numbers(v["shape"])}'+
            '},'+integer(v['offset'])+','+numbers(v['strides'])+'}' for v in temporaries])
        access_suffix = (access_suffix or ',nullptr') + f',{len(temporaries)},{temp_table},1,' + array('uint32_t',[str(a) for a in aliases])
    lines.append('const aks_deployment_spec '+name+' = {'+
        f'{{1,{len(spec["inputs"])},{len(spec["outputs"])},{spec["workers"]},{integer(spec["workspace"])}}},'+
        f'{inputs},{outputs},{spec["machine"]},{int(spec["strided_outputs"])},{int(spec["inplace"])},'+
        f'{spec["hwcap"]}ULL,{spec["hwcap2"]}ULL,{spec["sve_bytes"]},{spec["sme_bytes"]},'+
        f'{len(spec["files"])},{len(spec["libraries"])},{len(spec["tasks"])},{len(spec["stages"])},'+
        f'{files},{libraries},{tasks},{stages},{spec["pool_file"]}'+access_suffix+'};')
    return '\n'.join(lines)+'\n'


def export_native_bundle(bundle, destination, *, compiler, host_only=False):
    """Export a standalone C ABI adapter; compilation happens only at export."""
    if not isinstance(bundle, OperatorBundle): bundle = OperatorBundle(bundle)
    spec = deployment_spec(bundle, host_only=host_only)
    source = emit_deployment(spec)
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    native = Path(__file__).parent/'native'
    with tempfile.TemporaryDirectory(prefix='.aks-native-export-', dir=destination.parent) as temporary:
        root = Path(temporary)/'bundle'
        root.mkdir()
        for entry in spec['files']:
            target = root/entry['path']
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(bundle._path(entry['path']), target)
            if file_hash(target) != entry['sha256']: raise ValueError('source bundle changed while copying')
        (root/'runtime').mkdir(exist_ok=True)
        header = root/'include/aks'
        header.mkdir(parents=True, exist_ok=True)
        for name in ('deployment.h','deployment_internal.h','pool.h'):
            shutil.copyfile(native/name, header/name)
        shutil.copyfile(native/'deployment.cpp', root/'runtime/deployment.cpp')
        (root/'runtime/native_plan.cpp').write_text(source, encoding='utf-8', newline='\n')
        (root/'runtime/native_plan.json').write_text(json.dumps(spec, indent=2)+'\n', encoding='utf-8', newline='\n')
        product = root/'runtime/operator.so'
        command = [compiler.identity['compiler'], *compiler.toolchain.flags, '-std=c++17', '-O3', '-shared', '-fPIC',
            '-pthread', '-I'+str(header), str(root/'runtime/deployment.cpp'), str(root/'runtime/native_plan.cpp'),
            '-lstdc++', '-ldl', '-lcrypto', '-o', str(product)]
        if os.environ.get('AKS_GCC_ROOT'):
            command.append('-Wl,-rpath,'+str(Path(os.environ['AKS_GCC_ROOT'])/'lib64'))
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        if result.returncode: raise RuntimeError('native deployment build failed: '+result.stderr)
        if _elf(product) != bundle.manifest['platform']: raise ValueError('deployment compiler target differs from bundle')
        bundle._validate()
        if not host_only:
            OperatorBundle(root)
        artifacts = ['runtime/operator.so','runtime/deployment.cpp','runtime/native_plan.cpp','runtime/native_plan.json',
                     'include/aks/deployment.h','include/aks/deployment_internal.h','include/aks/pool.h']
        manifest = dict(format='aks-native-adapter', version=1, library='runtime/operator.so',
            compiler=compiler.identity, command=command, dependencies=['libstdc++','libdl','libcrypto'],
            files={name:file_hash(root/name) for name in artifacts},
            bundle_manifest_sha256=file_hash(bundle.directory/'manifest.json'))
        if host_only:
            manifest['format'] = 'aks-native-host-adapter'
            manifest['files'].update({entry['path']:entry['sha256'] for entry in spec['files']})
        (root/'native.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8', newline='\n')
        if destination.exists(): raise FileExistsError(destination)
        os.rename(root,destination)
    return destination
