"""Build a standalone C ABI source-grid adapter without loading its kernels."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from .bundle import _elf
from .function_bundle import FunctionBundle
from .grid_tensor_plan import _view
from .native_deployment import DTYPES, emit_deployment
from .native_grid import grid_deployment_spec
from .runtime import file_hash
from .types import DType


def emit_grid(spec):
    wire = spec['template']
    files = {v['path']:v['sha256'] for v in spec['files']}
    if spec['pool_library'] is not None:
        files['include/aks/pool.h'] = files['grid/pool.h']
    paths = sorted(files)
    contract = lambda v: dict(dtype=DTYPES[v['dtype']], shape=v['shape'])
    aggregate = dict(format='aks-native-deployment',version=1,
        machine={'aarch64':183,'x86_64':62}[spec['platform']['machine']],
        inputs=[contract(v) for v in wire['inputs']], outputs=[contract(v) for v in wire['outputs']],
        workers=spec['workers'],workspace=wire['workspace'],strided_outputs=False,inplace=False,
        **spec['requirements'],files=[dict(path=p,sha256=files[p]) for p in paths],
        libraries=[dict(file=paths.index(v['path']), workspace=v['artifact']['metadata']['workspace_bytes'])
                   for v in spec['libraries']],tasks=[],stages=[],
        pool_file=-1 if spec['pool_library'] is None else paths.index(spec['pool_library']),
        input_access=[(1 | (2 if v.get('read') else 0) | (4 if v.get('write') else 0))
                      if v.get('reference') else 2 for v in wire['inputs']])
    lines = [emit_deployment(aggregate, name='aks_grid_provider'), '#include "grid_deployment_internal.h"']
    def number(n):
        if type(n) is not int or not 0 <= n < 2**63: raise ValueError('grid count exceeds int64')
        return str(n)+'ULL'
    def signed(n):
        if type(n) is not int or not -(1<<63) <= n < 1<<63: raise ValueError('grid offset exceeds int64')
        return '(-9223372036854775807LL-1)' if n == -(1<<63) else str(n)+'LL'
    def array(kind, values):
        name = 'grid_table_'+str(len(lines))
        lines.append('static const '+kind+' '+name+'[] = {'+(','.join(values) if values else '{}')+'};')
        return name
    def numbers(values): return array('int64_t', [signed(v) for v in values])
    def tensor(v): return '{'+f'{DTYPES[v["dtype"]]},{len(v["shape"])},{numbers(v["shape"])}'+'}'
    def view(v):
        return '{'+f'{v["root"]},{len(v["shape"])},{numbers(v["shape"])},{numbers(v["origin"])},'+numbers([x for row in v['strides'] for x in row])+'}'
    def binding(kind, v=None, step=0, axis=-1):
        return '{'+f'{kind},'+(view(v) if v is not None else '{}')+',{'+number(step)+','+str(axis)+'}}'
    ni, no, rank = len(wire['inputs']),len(wire['outputs']),len(wire['grid_shape'])
    def output_step(index):
        v=wire['outputs'][index]
        return math.prod(v['shape'][rank:])*DType(v['dtype']).itemsize
    def ordinary(v):
        root=v['root']
        if root==ni+no+len(wire['temporaries']): return binding(2,axis=v['origin'][1])
        if root<ni: return binding(0,v)
        if root<ni+no: return binding(0,v,step=output_step(root-ni))
        return binding(0,v,step=wire['program_stride'],axis=-2)
    def shared_input(v):
        kind,index=v
        if kind=='coordinate': return binding(2,axis=index)
        if kind=='unused': return binding(1,axis=index)
        if kind=='shared': return binding(3)
        if kind!='input': raise ValueError('invalid shared grid input')
        return binding(0,_view(index,tuple(wire['inputs'][index]['shape'])))
    groups=[]
    def stage(t, inputs, outputs, offset, step, parents):
        abi=3 if t['output_strides'] else 2
        return '{'+f'{t["library"]},{len(inputs)},{len(outputs)},{abi},'+array('aks_grid_bind_spec',inputs)+','+array('aks_grid_bind_spec',outputs)+','+number(offset)+','+number(step)+','+number(len(parents))+','+array('uint64_t',[number(v) for v in parents])+'}'
    def group(shape,slots,tasks):
        return '{'+f'{len(shape)},{len(tasks)},'+array('uint64_t',[number(v) for v in shape])+','+number(slots)+','+array('aks_grid_task_spec',tasks)+'}'
    shared='shared_domains' in wire
    if shared:
        for domain in wire['shared_domains']:
            tasks=[]
            for t in domain['stages']:
                outputs=[binding(1,axis=0) if i<0 else binding(0,
                    _view(ni+i,tuple(wire['outputs'][i]['shape'][rank:]), (0,)*rank),step=output_step(i))
                    for i in t['outputs']]
                tasks.append(stage(t,[shared_input(v) for v in t['bindings']],outputs,
                    t['workspace_offset'],t['workspace_step'],[]))
            groups.append(group(domain['shape'],domain['slots'],tasks))
    elif math.prod(wire['grid_shape']):
        groups.append(group(wire['grid_shape'],wire['workspace_slots'],[
            stage(t,[ordinary(v) for v in t['inputs']],[ordinary(v) for v in t['destinations']],
                  t['workspace'],wire['program_stride'],parents) for t,parents in zip(wire['tasks'],wire['parents'])]))
    temps=wire.get('temporaries',[])
    temp_table=array('aks_grid_temp_spec',['{'+tensor(v)+','+number(v['offset'])+'}' for v in temps])
    group_table=array('aks_grid_domain_spec',groups)
    copies=wire.get('copies',[])
    copy_table=array('aks_grid_copy_spec',['{'+f'{a},{b}'+'}' for a,b in copies])
    guards='nullptr'
    if 'preparation_bindings' in wire:
        guards=array('aks_grid_binding_guard',['{'+f'{v["storage"]},'+signed(v['offset'])+','+numbers(v['strides'])+'}' for v in wire['preparation_bindings']])
    axes=wire.get('domain_axes',[])
    domains=math.prod(wire['grid_shape'][a] for a in axes) if axes else 0
    if 'domain_partition' in wire:
        domains *= wire['domain_partition'][1]
    lines.append('const aks_source_grid_spec aks_exported_grid = {&aks_grid_provider,'+
        number(math.prod(wire['grid_shape']))+','+number(wire.get('program_stride',0))+','+
        f'{rank},{len(temps)},{len(groups)},{len(copies)},'+f'{temp_table},{group_table},{copy_table},{guards},'+
        str(spec['domain_library'] if spec['domain_library'] is not None else -1)+','+
        number(domains)+','+number(wire.get('domain_stride',0))+','+number(min(domains,spec['workers']))+','+
        f"{int(shared)},{spec['workspace_alignment']},{int('partition' in spec)}"+'};')
    return '\n'.join(lines)+'\n'


def export_native_grid(bundle, destination, *, compiler, host_only=False, partition=None):
    destination=Path(destination).absolute()
    if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
    if not isinstance(bundle,FunctionBundle): bundle=FunctionBundle(bundle)
    source_spec=grid_deployment_spec(bundle)
    spec=source_spec
    if host_only:
        kernels = {entry['path'] for entry in source_spec['libraries']}
        files = [entry for entry in source_spec['files']
                 if entry['path'] in kernels or 'licenses' in Path(entry['path']).parts]
        spec = dict(source_spec, files=files, pool_library=None)
    if partition is not None:
        library, record, plan = partition
        wire = spec['template']
        if (tuple(wire['grid_shape']) != plan.grid or len(wire.get('tasks', ())) != 1
                or plan.scratch_stride not in (0, wire['program_stride'])):
            raise ValueError('compiled partition layout differs from the grid plan')
        entry = dict(path='runtime/partition.so', sha256=record['library_sha256'])
        spec = dict(spec, partition=entry['path'], files=[*spec['files'], entry])
    source=emit_grid(spec)
    destination.parent.mkdir(parents=True,exist_ok=True)
    native=Path(__file__).parent/'native'
    with tempfile.TemporaryDirectory(prefix='.aks-native-grid-',dir=destination.parent) as temporary:
        root=Path(temporary)/'bundle'; root.mkdir()
        for entry in spec['files']:
            target=root/entry['path']; target.parent.mkdir(parents=True,exist_ok=True)
            origin = library if entry['path']==spec.get('partition') else bundle._path(entry['path'])
            shutil.copyfile(origin,target)
            if file_hash(target)!=entry['sha256']: raise ValueError('source grid changed while copying')
        header=root/'include/aks'; header.mkdir(parents=True,exist_ok=True)
        runtime=root/'runtime'; runtime.mkdir(exist_ok=True)
        headers=('deployment.h','deployment_internal.h','pool.h','graph.h','grid_slots.h','graph_sequence.h',
                 'grid_deployment.h','grid_deployment_internal.h','grid_contract.h','grid_program.h')
        for name in headers: shutil.copyfile(native/name,header/name)
        for name in ('deployment.cpp','grid_deployment.cpp'): shutil.copyfile(native/name,runtime/name)
        (runtime/'grid_plan.cpp').write_text(source)
        (runtime/'grid_plan.json').write_text(json.dumps(spec,indent=2)+'\n')
        product=runtime/'grid.so'
        command=[compiler.identity['compiler'],*compiler.toolchain.flags,'-std=c++17','-O3','-shared','-fPIC','-pthread',
                 '-I'+str(header),str(runtime/'grid_deployment.cpp'),str(runtime/'grid_plan.cpp'),'-lstdc++','-ldl','-lcrypto','-o',str(product)]
        if os.environ.get('AKS_GCC_ROOT'): command.append('-Wl,-rpath,'+str(Path(os.environ['AKS_GCC_ROOT'])/'lib64'))
        result=subprocess.run(command,capture_output=True,text=True,timeout=120)
        if result.returncode: raise RuntimeError('native grid build failed: '+result.stderr)
        if _elf(product)!=spec['platform']: raise ValueError('native grid compiler target differs')
        if grid_deployment_spec(bundle)!=source_spec: raise ValueError('source grid changed during export')
        if not host_only:
            FunctionBundle(root)
        artifacts=['include/aks/'+v for v in headers]+['runtime/'+v for v in ('deployment.cpp','grid_deployment.cpp','grid_plan.cpp','grid_plan.json','grid.so')]
        if partition is not None: artifacts.append(spec['partition'])
        provenance = next(v['sha256'] for v in source_spec['files'] if v['path']=='function.json')
        manifest = dict(format='aks-native-grid-adapter',version=1,
            library='runtime/grid.so',compiler=compiler.identity,files={p:file_hash(root/p) for p in artifacts},
            function_sha256=provenance)
        if host_only:
            manifest.update(format='aks-native-host-grid',source_function_sha256=manifest.pop('function_sha256'))
            manifest['files'].update({v['path']:v['sha256'] for v in spec['files']})
        (root/'native-grid.json').write_text(json.dumps(manifest,indent=2)+'\n')
        if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
        os.rename(root,destination)
    return destination
