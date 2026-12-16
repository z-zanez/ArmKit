"""Grid launch metadata and pool artifacts for source-function bundles."""

import math
from contextlib import nullcontext
from pathlib import Path
import shutil

from .bundle import _elf
from .grid_context import validate_grid
from .runtime import file_hash
from .types import DType


def export_grid(compiled, root):
    from .source_grid import GridArtifact
    shape = validate_grid(compiled.grid)
    data = dict(shape=list(shape), pool=None)
    if not math.prod(shape): return data
    unloaded = type(compiled) is GridArtifact
    pool = None if unloaded else compiled._get_pool()
    with nullcontext() if unloaded else pool._borrow():
        library = Path(compiled.pool_library if unloaded else pool.library)
        if unloaded and file_hash(library) != compiled.pool_sha256:
            raise ValueError('grid pool library differs from compiled artifact hash')
        files = {}
        artifacts = [(library, 'grid/pool.so'),
                     (Path(__file__).parent/'native/pool.h', 'grid/pool.h')]
        if compiled.core.schedule is None:
            artifacts.append((Path(__file__).parent/'native/graph.h', 'grid/graph.h'))
        if getattr(compiled, '_shared', None) is not None:
            artifacts.extend((Path(__file__).parent/'native'/name, 'grid/'+name)
                             for name in ('graph.h', 'graph_sequence.h', 'grid_slots.h'))
        for source, name in artifacts:
            if source.is_symlink(): raise ValueError('linked grid artifacts are unsupported')
            digest = file_hash(source)
            destination = root/name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            if file_hash(destination) != digest or file_hash(source) != digest:
                raise RuntimeError('grid artifact changed while exporting')
            files[name] = digest
        if unloaded and files['grid/pool.so'] != compiled.pool_sha256:
            raise ValueError('grid pool library differs from compiled artifact hash')
        data['pool'] = dict(abi=1, workers=compiled._workers if unloaded else len(pool.cpus), files=files)
    return data


def inspect_grid(bundle):
    data = bundle.manifest['grid']
    fields = {'shape', 'pool', 'host_workers'} if bundle._host_grid else {'shape', 'pool'}
    if type(data) is not dict or set(data) != fields or type(data['shape']) is not list:
        raise ValueError('invalid grid launch metadata')
    shape = validate_grid(data['shape'])
    expected = 'composition' if bundle.manifest['version'] == 4 else 'serial'
    if bundle.native.manifest['kind'] != expected:
        raise ValueError('grid programs require serial kernels or a checked serial-stage composition')
    names = {f'_aks_grid_id_{axis}' for axis in range(len(shape))}
    for node in bundle.kernel.inputs:
        if node.attr('name').startswith('_aks_grid_id_'):
            if node.attr('name') not in names or node.shape != () or node.dtype != DType.I32 or node.op != 'input':
                raise ValueError('invalid hidden grid coordinate input')
    pool = data['pool']
    if bundle._host_grid:
        workers = data['host_workers']
        if pool is not None or type(workers) is not int or not 1 <= workers <= 2**31 - 1:
            raise ValueError('invalid host grid worker count')
        return shape
    if not math.prod(shape):
        if pool is not None: raise ValueError('empty grids must not carry a pool')
        return shape
    expected_files = {'grid/pool.so', 'grid/pool.h'}
    if bundle.manifest['version'] == 4: expected_files.add('grid/graph.h')
    if bundle.manifest['version'] == 7:
        expected_files.update(('grid/graph.h', 'grid/graph_sequence.h', 'grid/grid_slots.h'))
    if (type(pool) is not dict or set(pool) != {'abi', 'workers', 'files'}
            or type(pool['abi']) is not int or pool['abi'] != 1
            or type(pool['workers']) is not int or pool['workers'] <= 0
            or type(pool['files']) is not dict or set(pool['files']) != expected_files):
        raise ValueError('invalid grid pool metadata')
    for name, digest in pool['files'].items():
        if file_hash(bundle._path(name)) != digest:
            raise ValueError('grid pool artifact hash mismatch')
        if bundle.manifest['version'] in (4, 7) and name.endswith('.h'):
            if digest != file_hash(Path(__file__).parent/'native'/Path(name).name):
                raise ValueError('grid composition runtime header mismatch')
    if _elf(bundle._path('grid/pool.so')) != bundle.native.manifest['platform']:
        raise ValueError('grid pool platform mismatch')
    return shape
