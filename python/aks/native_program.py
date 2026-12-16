"""Compile address-free whole-program C adapters over existing numerical code."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from .bundle import _elf
from .native_deployment import deployment_spec, emit_deployment
from .program_bundle import ProgramBundle, _dtype, _layout_plan
from .runtime import file_hash


def program_spec(bundle):
    if not isinstance(bundle, ProgramBundle): bundle = ProgramBundle(bundle)
    bundle._validate()
    data = bundle.manifest
    if _layout_plan(data).to_dict() != data['dependency_plan']:
        raise ValueError('serialized program memory dependencies differ')
    operators = [deployment_spec(operator) for operator in bundle._operators]
    if data['version'] == 2:
        from .program_preparation_bundle import native_preparation_plan
        data, operators = native_preparation_plan(bundle, data, operators)
    # The standalone C adapter retains a static workspace contract. Give any
    # layout-tightened Python binding private storage for that full contract.
    replaced_workspace = False
    for call in data['calls']:
        view = data['views'][call['workspace']]
        needed = operators[call['operator']]['workspace']
        if math.prod(view['shape']) * _dtype(view['dtype']).itemsize < needed:
            slot = len(data['storages'])
            data['storages'].append(dict(bytes=needed, anchor=None))
            call['workspace'] = len(data['views'])
            data['views'].append(dict(dtype='uint8', shape=[needed], strides=[1],
                                     offset=0, storage=slot, writeable=True))
            replaced_workspace = True
    if replaced_workspace:
        from .program_preparation_bundle import _prune_native_storage
        _prune_native_storage(data)
    files = dict(data['files'], **{'program.json':file_hash(bundle.directory/'program.json'),
        'include/aks/pool.h':data['files']['runtime/pool.h'],
        'include/aks/graph.h':data['files']['runtime/graph.h']})
    paths = sorted(files)
    aggregate = dict(format='aks-native-deployment',version=1,
        machine={'aarch64':183,'x86_64':62}[data['platform']['machine']], inputs=[],outputs=[],
        workers=data['workers'],workspace=0,strided_outputs=True,inplace=False,hwcap=0,hwcap2=0,
        sve_bytes=0,sme_bytes=0,files=[dict(path=p,sha256=files[p]) for p in paths],
        libraries=[],tasks=[],stages=[],pool_file=paths.index('runtime/pool.so'))
    for operator in operators:
        for field in ('hwcap','hwcap2'): aggregate[field] |= operator[field]
        for field in ('sve_bytes','sme_bytes'):
            value = operator[field]
            if value and aggregate[field] not in (0,value): raise ValueError('inconsistent program vector lengths')
            aggregate[field] = value or aggregate[field]
    dtype_codes = {name:code for name,code in
        (('float32',1),('float64',2),('float16',3),('bfloat16',4),('int8',5),('uint8',6),('int32',7),('bool',8))}
    views = []
    for view in data['views']:
        dtype = _dtype(view['dtype'])
        if dtype.name not in dtype_codes: raise ValueError('unsupported native program storage dtype: '+dtype.name)
        if any(s % dtype.itemsize for s in view['strides']): raise ValueError('native strides must be whole elements')
        views.append(dict(view,dtype=dtype_codes[dtype.name],strides=[s//dtype.itemsize for s in view['strides']]))
    names = list(data['bindings'])
    storages = [dict(bytes=s['bytes'],anchor=-1 if s['anchor'] is None else names.index(s['anchor'])) for s in data['storages']]
    branches = []
    for index in data['sequence']:
        offset, pieces = 0, []
        for stage in operators[data['calls'][index]['operator']]['stages']:
            pieces.append(dict(call=index,first=offset,count=stage['count'],policy=stage['policy']))
            offset += stage['count']
        branches.append(pieces)
    groups = []
    if data['policy']=='ready':
        from .preparation_dependencies import (PreparationGroup, preparation_groups,
                                               ready_dependencies, coalesce_ready_groups)
        layouts, shared_layouts = [], {}
        for index, branch in enumerate(branches):
            call_index = data['sequence'][index]
            operator = bundle._operators[data['calls'][call_index]['operator']] if data['version'] != 2 else None
            if operator is not None and hasattr(operator, '_shared_stages'):
                key = id(operator._shared_stages)
                if key not in shared_layouts:
                    shared_layouts[key] = preparation_groups(operator._shared_stages)
                layout = shared_layouts[key]
            else:
                layout = tuple(PreparationGroup(p['first'], p['count'], (i - 1,) if i else ())
                               for i, p in enumerate(branch))
            layouts.append(layout)
        edges = tuple((e['source'], e['target']) for e in data['dependency_plan']['edges'])
        layouts, parents = ready_dependencies(layouts, edges)
        for call_index, layout in zip(data['sequence'], layouts):
            groups.extend(dict(pieces=[dict(call=call_index,first=g.first,count=g.count)],policy=1)
                          for g in layout)
        runs, parents = coalesce_ready_groups(tuple(sum(p['count'] for p in g['pieces']) for g in groups), parents)
        groups = [dict(pieces=[piece for i in run for piece in groups[i]['pieces']], policy=1,
                       dependencies=list(values)) for run, values in zip(runs, parents)]
    else:
        for wave in data['dependency_plan']['stages']:
            policy = data['policy']
            if policy=='auto': policy = 'caller' if len(wave)==1 else 'dynamic'
            if policy=='caller':
                for index in wave:
                    groups.extend(dict(pieces=[piece],policy=piece['policy'],dependencies=[]) for piece in branches[index])
            else:
                for part in range(max((len(branches[i]) for i in wave),default=0)):
                    pieces = [branches[i][part] for i in wave if part < len(branches[i])]
                    groups.append(dict(pieces=pieces,policy=('static','dynamic').index(policy),dependencies=[]))
    if data['version'] == 1 and data['policy'] == 'auto':
        from .caller_companion import exported_companion
        for group in groups:
            if exported_companion(bundle, operators, data['calls'], group, data['workers']):
                group['policy'] = 3
        if '#define AKS_POOL_STATIC_PARTICIPANT_SUPPORTED 1' in bundle._path('runtime/pool.h').read_text():
            from .caller_participant import exported_participants
            for index in exported_participants(bundle, operators, data['calls'], groups, data['workers']):
                groups[index]['policy'] = 4
    return dict(format='aks-native-program',version=1,aggregate=aggregate,operators=operators,
        operator_paths=data['operators'],views=views,storages=storages,calls=data['calls'],
        bindings=[dict(name=n,view=data['bindings'][n]) for n in names],groups=groups,
        ready=data['policy']=='ready',private_bytes=sum(s['bytes'] for s in storages if s['anchor']<0))


def emit_program(spec):
    lines = ['#include "program_internal.h"',emit_deployment(spec['aggregate'],name='program_pool')]
    for index,operator in enumerate(spec['operators']): lines.append(emit_deployment(operator,name=f'program_op_{index}'))
    def integer(value):
        if type(value) is not int or not -(1<<63) <= value < (1<<63): raise ValueError('program integer exceeds int64')
        return '(-9223372036854775807LL-1)' if value==-(1<<63) else str(value)+'LL'
    def array(kind,values):
        name = 'program_table_'+str(len(lines))
        lines.append('static const '+kind+' '+name+'[] = {'+(','.join(values) if values else '{}')+'};')
        return name
    def ints(kind,values): return array(kind,[integer(v) for v in values])
    operators = array('aks_program_operator_spec',[f'{{{json.dumps(path)},&program_op_{i}}}' for i,path in enumerate(spec['operator_paths'])])
    views = array('aks_program_view_spec',[f'{{{v["storage"]},{integer(v["offset"])},'
        f'{{{v["dtype"]},{len(v["shape"])},{ints("int64_t",v["shape"])}}},'
        f'{ints("int64_t",v["strides"])},{int(v["writeable"])}}}' for v in spec['views']])
    storages = array('aks_program_storage_spec',[f'{{{integer(v["bytes"])},{v["anchor"]}}}' for v in spec['storages']])
    bindings = array('aks_program_binding_spec',[f'{{{json.dumps(v["name"])},{v["view"]}}}' for v in spec['bindings']])
    calls = array('aks_program_call_spec',[f'{{{v["operator"]},{len(v["inputs"])},{len(v["outputs"])},'
        f'{ints("uint32_t",v["inputs"])},{ints("uint32_t",v["outputs"])},{v["workspace"]}}}' for v in spec['calls']])
    def pieces(group):
        return array('aks_program_piece',[f'{{{p["call"]},{integer(p["first"])},{integer(p["count"])}}}' for p in group['pieces']])
    groups = array('aks_program_group_spec',[f'{{{len(g["pieces"])},{pieces(g)},{g["policy"]},'
        f'{len(g["dependencies"])},{ints("uint64_t",g["dependencies"])}}}' for g in spec['groups']])
    lines.append('const aks_program_spec aks_exported_program = {'+
        f'{{1,{len(spec["bindings"])},{spec["aggregate"]["workers"]},{int(spec["ready"])},{len(spec["storages"])},{integer(spec["private_bytes"])}}},&program_pool,'+
        f'{len(spec["operators"])},{operators},{len(spec["views"])},{views},{len(spec["storages"])},{storages},'+
        f'{bindings},{len(spec["calls"])},{calls},{len(spec["groups"])},{groups}'+'};')
    return '\n'.join(lines)+'\n'


def export_native_program(bundle,destination,*,compiler):
    """Build the C adapter at export time; consumers need neither Python nor a compiler."""
    if not isinstance(bundle,ProgramBundle): bundle = ProgramBundle(bundle)
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
    spec = program_spec(bundle)
    source = emit_program(spec)
    destination.parent.mkdir(parents=True,exist_ok=True)
    native = Path(__file__).parent/'native'
    with tempfile.TemporaryDirectory(prefix='.aks-native-program-',dir=destination.parent) as temporary:
        root = Path(temporary)/'program'
        root.mkdir()
        for name,digest in dict(bundle.manifest['files'],**{'program.json':file_hash(bundle.directory/'program.json')}).items():
            target = root/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(bundle._path(name),target)
            if file_hash(target)!=digest: raise ValueError('program changed during export')
        header = root/'include/aks'
        header.mkdir(parents=True)
        headers = ('pool.h','graph.h','deployment.h','deployment_internal.h','program.h','program_internal.h')
        for name in headers: shutil.copyfile(native/name,header/name)
        for name in ('deployment.cpp','program.cpp'): shutil.copyfile(native/name,root/'runtime'/name)
        (root/'runtime/program_plan.cpp').write_text(source,encoding='utf-8',newline='\n')
        (root/'runtime/program_plan.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf-8',newline='\n')
        product = root/'runtime/program.so'
        command = [compiler.identity['compiler'],*compiler.toolchain.flags,'-std=c++17','-O3','-shared','-fPIC',
            '-pthread','-I'+str(header),str(root/'runtime/program.cpp'),str(root/'runtime/program_plan.cpp'),
            '-lstdc++','-ldl','-lcrypto','-o',str(product)]
        if os.environ.get('AKS_GCC_ROOT'): command.append('-Wl,-rpath,'+str(Path(os.environ['AKS_GCC_ROOT'])/'lib64'))
        result = subprocess.run(command,capture_output=True,text=True,timeout=120)
        if result.returncode: raise RuntimeError('native program build failed: '+result.stderr)
        if _elf(product)!=bundle.manifest['platform']: raise ValueError('program compiler target differs')
        bundle._validate()
        ProgramBundle(root)
        artifacts = ['runtime/'+n for n in ('program.so','program.cpp','deployment.cpp','program_plan.cpp','program_plan.json')]
        artifacts += ['include/aks/'+n for n in headers]
        manifest = dict(format='aks-native-program-adapter',version=1,library='runtime/program.so',
            compiler=compiler.identity,command=command,dependencies=['libstdc++','libdl','libcrypto'],
            files={n:file_hash(root/n) for n in artifacts},program_manifest_sha256=file_hash(root/'program.json'))
        (root/'native-program.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8',newline='\n')
        if destination.exists(): raise FileExistsError(destination)
        os.rename(root,destination)
    return destination
