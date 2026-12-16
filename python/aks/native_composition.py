"""Metadata-only standalone compositions over the ordinary native C ABI.

Child partitioning and preparation phases are retained. Affine task views are
composed onto public tensors and compiler-owned temporary roots; no sample
arrays, loaded numerical libraries or build-host worker pool are needed.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

from .bundle import OperatorBundle, _elf, export_bundle
from .composition import _composition_bindings
from .grid_outputs import output_aliases
from .grid_tensor_plan import _dependencies, _view
from .native_deployment import DTYPES, deployment_spec, emit_deployment
from .runtime import file_hash


def compose_view(child, parent):
    """Compose two integer affine maps without assuming contiguous storage."""
    rank = len(parent['origin'])
    if len(child['origin']) != len(parent['shape']):
        raise ValueError('composition view ranks differ')
    return dict(root=parent['root'], shape=list(child['shape']),
        origin=[parent['origin'][j] + sum(a*b[j] for a,b in zip(child['origin'],parent['strides']))
                for j in range(rank)],
        strides=[[sum(a*b[j] for a,b in zip(row,parent['strides'])) for j in range(rank)]
                 for row in child['strides']])


def composition_spec(plan, bundles, root, *, host_only=False):
    """Use the inspected stage/storage plan and validated unloaded artifacts."""
    root = Path(root)
    if len(bundles) != len(plan.stages) or not bundles:
        raise ValueError('composition artifact count differs')
    operators = [deployment_spec(bundle, host_only=host_only) for bundle in bundles]
    def schedule(bundle):
        data = bundle.manifest
        return (data['schedule'] if data['kind'] == 'parallel' else
                data['libraries'][data['children'][0]]['artifact']['metadata']['schedule'])
    if any(bundle.kernel.digest != stage.kernel.digest or
           schedule(bundle) != stage.schedule.to_dict() or spec['workspace'] != member.workspace_bytes
           for bundle,stage,spec,member in zip(bundles,plan.stages,operators,plan.estimate.members)):
        raise ValueError('composition artifact differs from selected plan')
    if any(spec['workers'] not in (0, plan.estimate.workers) for spec in operators):
        raise ValueError('composition stages require one shared worker budget')
    if any(spec['machine'] != operators[0]['machine'] for spec in operators):
        raise ValueError('composition platforms differ')
    ni, no = len(plan.kernel.inputs), len(plan.kernel.outputs)
    names = {n.attr('name'): _view(i,n.shape) for i,n in enumerate(plan.kernel.inputs)}
    aliases = output_aliases(plan.kernel, True)
    outputs = {node:_view(ni+aliases[i],plan.kernel.nodes[node].shape)
               for i,node in enumerate(plan.output_ids)}
    temps, internal = [], {}
    for i,(node,offset) in enumerate(zip(plan.intermediate_ids,plan.intermediate_layout[0])):
        tensor = plan.kernel.nodes[node]
        layout = plan.intermediate_view(node,offset)
        if any(s % tensor.dtype.itemsize for s in layout.strides):
            raise ValueError('temporary strides must be whole elements')
        temps.append(dict(dtype=DTYPES[tensor.dtype.value],shape=list(tensor.shape),offset=offset,
                          strides=[s//tensor.dtype.itemsize for s in layout.strides]))
        internal[node] = _view(ni+no+i,tensor.shape)
    values, destinations = _composition_bindings(plan,names,outputs,internal)
    children = [SimpleNamespace(kernel=s.kernel,workspace_bytes=m.workspace_bytes)
                for s,m in zip(plan.stages,plan.estimate.members)]
    dependencies = _dependencies(plan,children)
    files, libraries, branch_tasks, branches = {}, [], [], []
    for i,(op,bundle,stage) in enumerate(zip(operators,bundles,plan.stages)):
        prefix = f'operators/{i}/'
        files.update((prefix+f['path'],f['sha256']) for f in op['files'])
        mapping = []
        for library in op['libraries']:
            mapping.append(len(libraries))
            libraries.append(dict(path=prefix+op['files'][library['file']]['path'],workspace=library['workspace']))
        inputs = [values[i][n.attr('name')] for n in stage.kernel.inputs]
        offset = plan.intermediate_layout[1]+plan.scratch_layout[0][i]
        tasks = [dict(library=mapping[t['library']],abi=t['abi'],workspace=offset+t['workspace'],
                 inputs=[compose_view(v,inputs[v['root']]) for v in t['inputs']],
                 outputs=[compose_view(v,destinations[i][v['root']]) for v in t['outputs']]) for t in op['tasks']]
        branch_tasks.append(tasks)
        cursor, parts = 0, []
        for part in op['stages']:
            parts.append(dict(call=i,first=cursor,count=part['count'],policy=part['policy']))
            cursor += part['count']
        if cursor != len(tasks): raise ValueError('incomplete composition child task plan')
        branches.append(parts)
    # Match the existing auto policy: singleton dependency waves preserve the
    # child's phases/policy; independent branches advance by barriered phases.
    groups = []
    for wave in dependencies.stages:
        if len(wave) == 1:
            groups.extend(dict(pieces=[piece],policy=piece['policy']) for piece in branches[wave[0]])
        else:
            for part in range(max(len(branches[i]) for i in wave)):
                pieces = [branches[i][part] for i in wave if part < len(branches[i])]
                groups.append(dict(pieces=pieces,policy=1))
    from .caller_companion import exported_companion
    from .caller_participant import exported_participants
    holder = SimpleNamespace(_operators=bundles)
    calls = [dict(operator=i) for i in range(len(bundles))]
    for group in groups:
        if exported_companion(holder,operators,calls,group,plan.estimate.workers): group['policy']=3
    for i in exported_participants(holder,operators,calls,groups,plan.estimate.workers): groups[i]['policy']=4
    tasks, stages = [], []
    for group in groups:
        begin = len(tasks)
        for p in group['pieces']: tasks.extend(branch_tasks[p['call']][p['first']:p['first']+p['count']])
        stages.append(dict(count=len(tasks)-begin,policy=group['policy']))
    for name in (('composition.json',) if host_only else ('runtime/pool.so','include/aks/pool.h','composition.json')):
        files[name] = file_hash(root/name)
    paths = sorted(files)
    libraries = [dict(file=paths.index(v['path']),workspace=v['workspace']) for v in libraries]
    spec = dict(format='aks-native-deployment',version=1,machine=operators[0]['machine'],
        inputs=[dict(dtype=DTYPES[n.dtype.value],shape=list(n.shape)) for n in plan.kernel.inputs],
        outputs=[dict(dtype=DTYPES[n.dtype.value],shape=list(n.shape)) for n in plan.kernel.outputs],
        workers=plan.estimate.workers,workspace=plan.workspace_bytes,strided_outputs=all(
            op['strided_outputs'] for op,s in zip(operators,plan.stages) if set(s.outputs)&set(plan.output_ids)),
        inplace=False,hwcap=0,hwcap2=0,sve_bytes=0,sme_bytes=0,
        files=[dict(path=p,sha256=files[p]) for p in paths],libraries=libraries,tasks=tasks,stages=stages,
        pool_file=-1 if host_only else paths.index('runtime/pool.so'),temporaries=temps,output_aliases=list(aliases),
        composition_dependencies=dependencies.to_dict(),composition_groups=groups)
    for op in operators:
        for key in ('hwcap','hwcap2'): spec[key] |= op[key]
        for key in ('sve_bytes','sme_bytes'):
            if op[key] and spec[key] not in (0,op[key]): raise ValueError('composition vector lengths differ')
            spec[key] = op[key] or spec[key]
    from .access import input_accesses
    access = input_accesses(plan.kernel)
    if any(r.reference for r in access):
        spec['input_access'] = [int(r.reference)|(int(r.read)<<1)|(int(r.write)<<2) for r in access]
    return spec


def export_native_composition(plan,destination,*,compiler,host_only=False):
    """Compile and atomically publish the complete ordinary-Operator adapter."""
    from .pool import build_pool_library
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    native = Path(__file__).parent/'native'
    with tempfile.TemporaryDirectory(prefix='.aks-composition-',dir=destination.parent) as temporary:
        root = Path(temporary)/'bundle'; root.mkdir()
        stages_root = Path(temporary)/'validated' if host_only else root
        bundles = []
        for i,stage in enumerate(plan.stages):
            artifact = compiler.compile(stage.kernel,schedule=stage.schedule,backend=plan.backend,target=plan.target)
            path = stages_root/f'operators/{i}'
            export_bundle(artifact,path); bundles.append(OperatorBundle(path))
        header = root/'include/aks'; header.mkdir(parents=True)
        runtime = root/'runtime'; runtime.mkdir()
        headers = ('deployment.h','deployment_internal.h','pool.h')
        for name in headers: shutil.copyfile(native/name,header/name)
        if not host_only:
            pool = Path(build_pool_library(compiler)); shutil.copyfile(pool,runtime/'pool.so')
            if file_hash(pool)!=file_hash(runtime/'pool.so'): raise ValueError('composition pool changed during copy')
            if any(_elf(pool)!=b.manifest['platform'] for b in bundles): raise ValueError('composition pool platform differs')
        record = dict(format='aks-native-composition',version=1,kernel=plan.kernel.to_dict(),
            backend=plan.backend,target=plan.target.to_dict(),workers=plan.estimate.workers,
            stages=[dict(schedule=s.schedule.to_dict(),inputs=s.inputs,outputs=s.outputs) for s in plan.stages],
            dependencies=plan.dependencies,intermediate_layout=plan.intermediate_layout,
            intermediate_ids=plan.intermediate_ids,column_major=plan.column_major,
            scratch_layout=plan.scratch_layout,workspace_bytes=plan.workspace_bytes)
        (root/'composition.json').write_text(json.dumps(record,indent=2)+'\n')
        spec = composition_spec(plan,bundles,root,host_only=host_only)
        if host_only:
            for entry in spec['files']:
                relative = Path(entry['path'])
                if relative.parts[0] == 'operators':
                    target = root/relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(stages_root/relative, target)
                    if file_hash(target)!=entry['sha256']:
                        raise ValueError('composition library or license changed during copy')
        shutil.copyfile(native/'deployment.cpp',runtime/'deployment.cpp')
        (runtime/'native_plan.cpp').write_text(emit_deployment(spec))
        (runtime/'native_plan.json').write_text(json.dumps(spec,indent=2)+'\n')
        product = runtime/'operator.so'
        command = [compiler.identity['compiler'],*compiler.toolchain.flags,'-std=c++17','-O3','-shared','-fPIC',
            '-pthread','-I'+str(header),str(runtime/'deployment.cpp'),str(runtime/'native_plan.cpp'),
            '-lstdc++','-ldl','-lcrypto','-o',str(product)]
        if os.environ.get('AKS_GCC_ROOT'): command.append('-Wl,-rpath,'+str(Path(os.environ['AKS_GCC_ROOT'])/'lib64'))
        result = subprocess.run(command,capture_output=True,text=True,timeout=120)
        if result.returncode: raise RuntimeError('native composition build failed: '+result.stderr)
        if _elf(product)!=bundles[0].manifest['platform']: raise ValueError('composition compiler target differs')
        if composition_spec(plan,bundles,root,host_only=host_only)!=spec: raise ValueError('composition changed during native export')
        artifacts = ['runtime/'+n for n in ('operator.so','deployment.cpp','native_plan.cpp','native_plan.json')]
        artifacts += ['include/aks/'+n for n in headers]
        if host_only:
            artifacts.extend(entry['path'] for entry in spec['files'])
        (root/'native.json').write_text(json.dumps(dict(format='aks-native-host-composition' if host_only else 'aks-native-composition-adapter',version=1,
            library='runtime/operator.so',compiler=compiler.identity,command=command,
            files={name:file_hash(root/name) for name in artifacts},
            composition_sha256=file_hash(root/'composition.json')),indent=2)+'\n')
        if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
        os.rename(root,destination)
    return destination
