"""Versioned, relocatable operator bundles. Load only trusted native libraries.

Hashes detect damage, not malicious code. Keep a bundle immutable throughout
inspection, loading and execution; concurrent replacement is unsupported.
"""

from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import tempfile

from .ir import Kernel
from .partition import partition
from .runtime import Executable, KernelArtifact, file_hash
from .schedule import Schedule
from .target import Target
from .output_layout import kernel_abi


FORMAT = 'aks-operator-bundle'
VERSION = 1
STAGED_VERSION = 2


def _compatible_pool_header(checksum):
    # ABI 1 predecessor: same structs and entry signatures, before policy 4.
    predecessor = 'c701acb17ed2dd3c7c42d01f793b603db23db1dc7a8a2a07cfbc49248614c705'
    # The OpenMP migration also revised header comments without changing ABI 1.
    previous = '58dc7625edd817bf4a0a4532b7c3388551d73d7d85fe2c939971c07839786049'
    return checksum in (predecessor, previous, file_hash(Path(__file__).parent / 'native/pool.h'))


def _json(path):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result: raise ValueError(f'duplicate JSON key: {key}')
            result[key] = value
        return result
    def invalid(value): raise ValueError(f'invalid JSON constant: {value}')
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique, parse_constant=invalid)


def _elf(path):
    with path.open('rb') as stream: header = stream.read(64)
    if (len(header) != 64 or header[:7] != b'\x7fELF\x02\x01\x01'
            or struct.unpack_from('<H', header, 16)[0] != 3):
        raise ValueError('bundle requires a little-endian ELF64 shared library')
    machine = struct.unpack_from('<H', header, 18)[0]
    if machine not in (62, 183): raise ValueError(f'unsupported ELF machine: {machine}')
    return {'system': 'Linux', 'machine': {62: 'x86_64', 183: 'aarch64'}[machine],
            'pointer_bits': 64, 'byteorder': 'little'}


def _requirements(metadata, *, staged=False):
    from .resources import resources_from_metadata
    resources_from_metadata(metadata)
    if 'preparation_stage' in metadata and not staged:
        raise ValueError('internal preparation stages require a staged bundle format')
    if staged and 'preparation_stage' not in metadata:
        raise ValueError('staged bundle contains a non-stage library')
    schedule = Schedule(**metadata['schedule'])
    target = metadata['target']
    if schedule.threads != 1: raise ValueError('library schedule must be serial')
    if schedule.matrix_engine == 'scalar':
        if target is not None: raise ValueError('unexpected scalar target requirements')
    else:
        if not isinstance(target, dict): raise ValueError('missing target requirements')
        checked = Target('bundle', **target)
        needed = {'sve'} if schedule.matrix_engine == 'sve' else {'sve', 'sve2', 'sme'}
        if not needed.issubset(checked.features): raise ValueError('incomplete target requirements')
        bits = checked.sve_bits if schedule.matrix_engine == 'sve' else checked.sme_bits
        if bits is None: raise ValueError('missing target vector length')
    return schedule


def _check_target(metadata, current):
    requirements = metadata['target']
    if requirements is not None:
        current.require(*requirements['features'])
        for field in ('sve_bits', 'sme_bits'):
            if field in requirements and getattr(current, field) != requirements[field]:
                raise ValueError(f'{field} differs from the compiled Arm schedule')


def export_bundle(executable, destination):
    """Publish a new directory; never overwrite an existing export or cache."""
    from .parallel import ParallelArtifact, ParallelExecutable
    unloaded = type(executable) is ParallelArtifact
    parallel = unloaded or type(executable) is ParallelExecutable
    if not parallel and type(executable) not in (Executable, KernelArtifact):
        raise TypeError('export requires a compiler-created executable or kernel artifact')
    shared = parallel and executable.schedule.shared_packing
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with executable.pool._borrow() if parallel and not unloaded else nullcontext():
        with tempfile.TemporaryDirectory(prefix='.aks-export-', dir=destination.parent) as temporary:
            root = Path(temporary) / 'bundle'
            root.mkdir()
            libraries, entries, children, systems = {}, {}, [], []

            def copy(source, name):
                source = Path(source)
                if source.is_symlink(): raise ValueError('linked source artifacts are unsupported')
                digest = file_hash(source)
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                if file_hash(target) != digest or file_hash(source) != digest:
                    raise RuntimeError('artifact changed while exporting')
                entries[name] = digest
                return digest

            for child in executable.artifact_children if parallel else (executable,):
                saved = json.loads(json.dumps(child.metadata, allow_nan=False))
                if saved['metadata']['kernel'] != child.kernel.to_dict(include_sources=False):
                    raise ValueError('executable metadata differs from its kernel')
                identity = hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest()
                name = 'kernels/' + identity + '/kernel.so'
                if identity not in libraries:
                    digest = copy(child.library, name)
                    if digest != saved['library_sha256']:
                        raise ValueError('library differs from compiled artifact hash')
                    systems.append(_elf(root / name))
                    libraries[identity] = {'library': name, 'artifact': saved}
                    suffix = '.ll' if saved['metadata']['backend'] == 'llvm' else '.c'
                    source = child.library.with_name('kernel' + suffix)
                    if source.exists():
                        source_name = 'kernels/' + identity + '/kernel' + suffix
                        if copy(source, source_name) != saved['metadata']['source_sha256']:
                            raise ValueError('generated source differs from compiled source hash')
                        libraries[identity]['source'] = source_name
                children.append(identity)
            if any(system != systems[0] for system in systems):
                raise ValueError('bundle libraries require different platforms')
            producer_ids = []
            if shared:
                count = len(executable._shared[1])
                producer_ids, children = children[:count], children[count:]
            manifest = {'format': FORMAT, 'version': STAGED_VERSION if shared else VERSION,
                'kernel_abi': max(v['artifact']['metadata']['abi'] for v in libraries.values()),
                'kind': 'parallel' if parallel else 'serial', 'platform': systems[0],
                'kernel': executable.kernel.to_dict(), 'libraries': libraries,
                'children': children, 'workspace_bytes': executable.workspace_bytes,
                'files': entries}
            if parallel:
                manifest.update(schedule=executable.schedule.to_dict(), plan=executable.plan.to_dict(),
                                workspace_offsets=list(executable.workspace_offsets))
                if shared:
                    manifest['shared_preparation'] = dict(producers=producer_ids,
                        plan=executable._shared[0].plan.to_dict())
                pool_name = 'runtime/pool.so'
                library = executable.pool_library if unloaded else executable.pool.library
                digest = copy(library, pool_name)
                if unloaded and digest != executable.pool_sha256:
                    raise ValueError('pool library differs from compiled artifact hash')
                if _elf(root / pool_name) != systems[0]: raise ValueError('pool platform mismatch')
                pool_header = Path(__file__).parent / 'native/pool.h'
                copy(pool_header, 'include/aks/pool.h')
                manifest['pool'] = {'abi': 1, 'library': pool_name,
                                    'header_sha256': file_hash(pool_header)}
            copy(Path(__file__).parent / 'native/kernel.h', 'include/aks/kernel.h')
            copy(Path(__file__).parent / 'native/prefix.h', 'include/aks/prefix.h')
            if any(v['artifact']['metadata']['schedule']['matrix_engine'] == 'sve' for v in libraries.values()) and any(
                    n.op == 'pow' for n in executable.kernel.semantic_nodes):
                copy(Path(__file__).parent / 'native/sve-pow.LICENSE', 'licenses/sve-pow.LICENSE')
                copy(Path(__file__).parent / 'native/sve-pow.PROVENANCE', 'licenses/sve-pow.PROVENANCE')
            if any(v['artifact']['metadata']['schedule']['matrix_engine'] == 'sve' for v in libraries.values()) and any(
                    n.op == 'exp' for n in executable.kernel.semantic_nodes):
                copy(Path(__file__).parent / 'native/sve-exp.LICENSE', 'licenses/sve-exp.LICENSE')
            if any(v['artifact']['metadata']['schedule']['matrix_engine'] == 'sve' for v in libraries.values()) and any(
                    n.op == 'log' for n in executable.kernel.semantic_nodes):
                copy(Path(__file__).parent / 'native/sve-log.LICENSE', 'licenses/sve-log.LICENSE')
            if any(v['artifact']['metadata']['schedule']['matrix_engine'] == 'sve' for v in libraries.values()) and any(
                    n.op == 'tanh' for n in executable.kernel.semantic_nodes):
                copy(Path(__file__).parent / 'native/sve-tanh.LICENSE', 'licenses/sve-tanh.LICENSE')
            if any(v['artifact']['metadata']['schedule']['matrix_engine'] == 'sve' for v in libraries.values()) and any(
                    n.op in {'sin', 'cos'} for n in executable.kernel.semantic_nodes):
                copy(Path(__file__).parent / 'native/sve-trig.LICENSE', 'licenses/sve-trig.LICENSE')
            (root / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n',
                                               encoding='utf-8')
            # Validate all contracts and hashes before publishing the directory.
            OperatorBundle(root)
            if destination.exists(): raise FileExistsError(destination)
            os.rename(root, destination)
    return destination


class OperatorBundle:
    """Inspect without executing code; create/load only in a trusted directory."""

    def __init__(self, directory):
        self.directory = Path(directory).absolute()
        if self.directory.is_symlink(): raise ValueError('bundle root cannot be a symlink')
        self._manifest = _json(self._path('manifest.json'))
        self._validate()

    @property
    def manifest(self):
        return json.loads(json.dumps(self._manifest))

    def _path(self, name):
        if (not isinstance(name, str) or not name or '\\' in name or ':' in name
                or any(part in ('', '.', '..') for part in name.split('/'))):
            raise ValueError('bundle paths must be relative and normalized')
        path = self.directory
        for part in name.split('/'):
            path = path / part
            if path.is_symlink(): raise ValueError(f'linked bundle path: {name}')
        if not path.is_file(): raise ValueError(f'missing bundle file: {name}')
        return path

    def _validate(self):
        data = self._manifest
        if (data.get('format') != FORMAT or type(data.get('version')) is not int
                or data['version'] not in (VERSION, STAGED_VERSION) or type(data.get('kernel_abi')) is not int
                or data['kernel_abi'] not in (2, 3) or data.get('kind') not in ('serial', 'parallel')):
            raise ValueError('unsupported bundle format, version or ABI')
        shared = data['version'] == STAGED_VERSION
        if shared and (data['kind'] != 'parallel' or not isinstance(data.get('shared_preparation'), dict)):
            raise ValueError('staged bundle requires a parallel preparation plan')
        if not shared and 'shared_preparation' in data:
            raise ValueError('shared preparation requires the staged bundle version')
        producers = data['shared_preparation'].get('producers') if shared else []
        if not isinstance(producers, list) or any(not isinstance(k, str) for k in producers):
            raise ValueError('invalid preparation library mapping')
        files = data['files']
        if not isinstance(files, dict) or not files: raise ValueError('missing bundle file hashes')
        for name, digest in files.items():
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(c not in '0123456789abcdef' for c in digest)):
                raise ValueError('invalid file digest')
            if file_hash(self._path(name)) != digest: raise ValueError(f'bundle hash mismatch: {name}')
        if 'include/aks/kernel.h' not in files: raise ValueError('missing kernel ABI header')
        self.kernel = Kernel.from_json(json.dumps(data['kernel']))
        if self.kernel.to_dict() != data['kernel']: raise ValueError('noncanonical kernel IR')
        if any(type(d) is not int for n in self.kernel.nodes for d in n.shape):
            raise ValueError('bundle kernels must have concrete shapes')
        libraries, children = data['libraries'], data['children']
        if (not isinstance(libraries, dict) or not libraries or not isinstance(children, list)
                or not children or any(not isinstance(k, str) for k in children)
                or set(children + producers) != set(libraries)):
            raise ValueError('invalid library/task mapping')
        self._kernels = {}
        for key, entry in libraries.items():
            name, saved = entry['library'], entry['artifact']
            if key != hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest():
                raise ValueError('artifact metadata digest mismatch')
            if name not in files or files[name] != saved['library_sha256']:
                raise ValueError('library is not covered by its artifact hash')
            if _elf(self._path(name)) != data['platform']: raise ValueError('library platform mismatch')
            metadata = saved['metadata']
            if type(metadata['abi']) is not int or metadata['abi'] != kernel_abi(Schedule(**metadata['schedule'])):
                raise ValueError('unsupported library ABI')
            if metadata['backend'] not in ('llvm', 'c'): raise ValueError('unsupported backend')
            if type(metadata['workspace_bytes']) is not int or metadata['workspace_bytes'] < 0:
                raise ValueError('invalid workspace contract')
            _requirements(metadata, staged=shared)
            kernel = Kernel.from_json(json.dumps(metadata['kernel']))
            if kernel.to_dict() != metadata['kernel']: raise ValueError('noncanonical child IR')
            from .access import validate_access_metadata
            validate_access_metadata(kernel, metadata)
            if any(type(d) is not int for n in kernel.nodes for d in n.shape):
                raise ValueError('child kernels must have concrete shapes')
            self._kernels[key] = kernel
            requirements = metadata['target']
            if Schedule(**metadata['schedule']).matrix_engine == 'sme':
                integer = any(n.op in ('matmul', 'batched_matmul', 'block_scaled_matmul') and n.args[0].dtype.value == 'i8'
                              for n in kernel.nodes)
                half = any(n.op in ('matmul', 'batched_matmul') and n.args[0].dtype.value == 'f16' for n in kernel.nodes)
                bfloat = any(n.op in ('matmul', 'batched_matmul') and n.args[0].dtype.value == 'bf16' for n in kernel.nodes)
                double = any(n.op in ('matmul', 'batched_matmul') and n.args[0].dtype.value == 'f64' for n in kernel.nodes)
                datatype = 'sme-f64f64' if double else ('sme-b16f32' if bfloat else ('sme-i8i32' if integer else ('sme-f16f32' if half else 'sme-f32f32')))
                if double and not requirements.get('sve_bits'):
                    raise ValueError('FP64 SME packing requires an ordinary SVE width')
                datatypes = (datatype,)
                from .region_sme import has_region_products, matrix_features
                from .sme_materialize import is_transpose
                from .sme_matvec import is_matvec
                direct_product = any(n.op in ('matmul', 'batched_matmul', 'block_scaled_matmul')
                                     for n in kernel.nodes)
                if (not direct_product or has_region_products(kernel) or is_transpose(kernel) or is_matvec(kernel) or
                        (bfloat and Schedule(**metadata['schedule']).bf16_mode == 'strict')):
                    from .arm_pipeline import planned_arm_program
                    # Reconstruct required instructions without a compiler or a
                    # host probe. Scalar regions and empty products need no MOPA.
                    target = Target('aarch64-linux-gnu', features=('sme', 'sve', 'sve2',
                        'sme-f32f32', 'sme-i8i32', 'sme-f16f32', 'sme-b16f32', 'sme-f64f64', 'sme-fa64'),
                        sve_bits=requirements.get('sve_bits'), sme_bits=requirements['sme_bits'])
                    from .resources import compilation_resources, resources_from_metadata
                    resources = resources_from_metadata(metadata)
                    with compilation_resources(resources):
                        datatypes = matrix_features(planned_arm_program(kernel, metadata['backend'],
                            Schedule(**metadata['schedule']), target if resources is None else resources.target))
                    if shared and metadata.get('preparation_stage', {}).get('role') == 'prepare':
                        # The exact producer instructions and capabilities are
                        # reconstructed by _validate_shared, not the full GEMM.
                        datatypes = ()
                if not set(datatypes) <= set(requirements['features']):
                    raise ValueError('missing SME datatype capability')
            if 'source' in entry and (entry['source'] not in files or
                    files[entry['source']] != metadata['source_sha256']):
                raise ValueError('source is not covered by its compiled source hash')
        if data['kernel_abi'] != max(v['artifact']['metadata']['abi'] for v in libraries.values()):
            raise ValueError('bundle and library ABI mismatch')
        if data['kind'] == 'serial':
            if len(children) != 1 or self._kernels[children[0]].digest != self.kernel.digest:
                raise ValueError('serial kernel mismatch')
            size = libraries[children[0]]['artifact']['metadata']['workspace_bytes']
        else:
            self.schedule = Schedule(**data['schedule'])
            if self.schedule.shared_packing != shared:
                raise ValueError('bundle version differs from shared-packing schedule')
            self.plan = partition(self.kernel, self.schedule)
            if self.plan.to_dict() != data['plan']:
                # Older bundles erased terminal transpose operations while
                # partitioning. Accept only that exact reconstructed plan.
                self.plan = partition(self.kernel, self.schedule, preserve_terminal_views=False)
            if self.plan.to_dict() != data['plan'] or len(children) != len(self.plan.tasks):
                raise ValueError('parallel plan differs from the declared kernel and schedule')
            if shared:
                size = self._validate_shared(producers, children, libraries)
                offsets = [0] * len(children)
            else:
                serial = self.schedule.child_schedule()
                offsets, size = [], 0
                for task, key in zip(self.plan.tasks, children):
                    metadata = libraries[key]['artifact']['metadata']
                    if self._kernels[key].digest != task.kernel.digest or metadata['schedule'] != serial.to_dict():
                        raise ValueError('child differs from the parallel plan')
                    offsets.append(size)
                    size += (metadata['workspace_bytes'] + 63) // 64 * 64
            if offsets != data['workspace_offsets']: raise ValueError('workspace offsets mismatch')
            pool = data['pool']
            if type(pool['abi']) is not int or pool['abi'] != 1:
                raise ValueError('unsupported pool ABI')
            if pool['library'] not in files or _elf(self._path(pool['library'])) != data['platform']:
                raise ValueError('invalid pool library')
            if files.get('include/aks/pool.h') != pool['header_sha256']:
                raise ValueError('pool header mismatch')
            if not _compatible_pool_header(pool['header_sha256']):
                raise ValueError('pool ABI header differs from installed runtime')
        if type(data['workspace_bytes']) is not int or data['workspace_bytes'] != size:
            raise ValueError('operator workspace mismatch')

    def _validate_shared(self, producers, children, libraries, *, legacy_rsqrt=False):
        from .resources import compilation_resources, resources_from_metadata
        metadata = libraries[children[0]]['artifact']['metadata']
        with compilation_resources(resources_from_metadata(metadata)):
            from .scale_words import validate_recorded
            return validate_recorded(self.kernel, self._validate_shared_resources,
                                     producers, children, libraries, legacy_rsqrt=legacy_rsqrt)

    def _validate_shared_resources(self, producers, children, libraries, *, legacy_rsqrt=False):
        """Reconstruct bindings, storage and stage code without a native compiler."""
        from .runtime import Compiler
        from .shared_launch import lower_shared, stage_source
        saved = self._manifest['shared_preparation']['plan']
        if not isinstance(saved, dict) or not isinstance(saved.get('target'), dict):
            raise ValueError('shared preparation target missing')
        def mismatch(stages, *, legacy_c_predicates=False, legacy_c_pointwise_masks=False):
            if saved != stages.plan.to_dict():
                return 'shared preparation plan differs from reconstructed dependencies'
            if len(producers) != len(stages.producers) or len(children) != len(stages.consumers):
                return 'shared preparation stage count mismatch'
            for spec, key in zip(stages.producers + stages.consumers, producers + children):
                metadata = libraries[key]['artifact']['metadata']
                compiler = Compiler.__new__(Compiler)
                compiler.identity = metadata['toolchain']
                source, _, expected = stage_source(compiler, spec, stages.plan, metadata['backend'],
                                                   legacy_c_predicates=legacy_c_predicates,
                                                   legacy_c_pointwise_masks=legacy_c_pointwise_masks)
                if metadata != expected:
                    return 'shared stage metadata differs from reconstructed program'
                if hashlib.sha256(source.encode()).hexdigest() != metadata['source_sha256']:
                    return 'shared stage source mismatch'
            return None

        def compatible(stages):
            error = mismatch(stages)
            if error is not None and any(libraries[k]['artifact']['metadata']['backend'] == 'c'
                                         for k in producers + children):
                # Recreate a complete old emission, retaining exact metadata and
                # source hashes. Never accept an arbitrary source mismatch.
                if mismatch(stages, legacy_c_pointwise_masks=True) is None:
                    return None
                if mismatch(stages, legacy_c_predicates=True) is None:
                    return None
            return error

        # Missing local preparation metadata identifies the historical stage
        # layout; reconstruct its exact code rather than upgrading its binaries.
        fuse_private = 'local_preparations' in saved
        legacy_block_plan = not any('origin_block_plan' in libraries[key]['artifact']['metadata']
                                    for key in children)
        stages = lower_shared(self.kernel, self.schedule, Target(**saved['target']),
                              fuse_private=fuse_private, legacy_block_plan=legacy_block_plan)
        error = compatible(stages)
        if error is not None and any(node.op == 'matmul' and node.args[0].dtype.value == 'f64'
                                     for node in self.kernel.nodes):
            for variant in ('legacy_fp64_segments', 'legacy_fp64_inactive', 'legacy_fp64_edges'):
                historical = lower_shared(self.kernel, self.schedule, Target(**saved['target']),
                    **{variant: True}, fuse_private=fuse_private, legacy_block_plan=legacy_block_plan)
                if compatible(historical) is None:
                    stages, error = historical, None
                    break
        if error is not None:
            # Reconstruct complete historical plans, never mix generations of
            # preparation metadata and consumer code to make a bundle load.
            variants = ((True, False, False), (False, True, False), (True, True, False),
                        (False, False, True), (True, False, True),
                        (False, True, True), (True, True, True))
            for old_grid, old_stride, old_matvec in variants:
                historical = lower_shared(self.kernel, self.schedule, Target(**saved['target']),
                    legacy_grid_output=old_grid, legacy_short_stride=old_stride,
                    legacy_matvec=old_matvec, fuse_private=fuse_private, legacy_block_plan=legacy_block_plan)
                if compatible(historical) is None:
                    stages = historical
                    break
            else:
                from .sve_root_math import root_kind, _legacy_lower
                if not legacy_rsqrt and any(root_kind(node) == 'rsqrt' for node in self.kernel.nodes):
                    return _legacy_lower(self._validate_shared, producers, children,
                                         libraries, legacy_rsqrt=True)
                raise ValueError(error)
        self._shared_stages = stages
        return saved['workspace_bytes']

    def _compatible(self, current=None):
        expected = self._manifest['platform']
        machine = {'arm64': 'aarch64', 'amd64': 'x86_64'}.get(platform.machine().lower(), platform.machine().lower())
        if platform.system() != expected['system'] or machine != expected['machine'] or struct.calcsize('P') != 8:
            raise ValueError('bundle does not match the current operating system and architecture')
        current = current or Target.host()
        for entry in self._manifest['libraries'].values():
            _check_target(entry['artifact']['metadata'], current)

    def create_pool(self, *, cpus=None, placement='first', numa_nodes=None, native_support=None):
        """Load the shipped pool with an explicit worker budget; no compiler needed."""
        from .pool import NativePool
        self._validate()
        if self._manifest['kind'] != 'parallel': raise ValueError('serial bundle does not need a pool')
        self._compatible()
        return NativePool._from_library(self._path(self._manifest['pool']['library']),
            self.schedule.threads, cpus=cpus, placement=placement, numa_nodes=numa_nodes, native_support=native_support)

    def load(self, *, pool=None):
        """Load all verified libraries, retaining the usual checked calling APIs."""
        from .parallel import ParallelExecutable
        from .pool import NativePool
        self._validate()
        parallel = self._manifest['kind'] == 'parallel'
        if parallel:
            if not isinstance(pool, NativePool) or len(pool.cpus) < self.schedule.threads:
                raise ValueError('parallel bundle requires a sufficient explicit NativePool')
            if len(pool.cpus) != self.schedule.threads:
                pool = pool._worker_view(self.schedule.threads)
        elif pool is not None:
            raise ValueError('serial bundle does not use a pool')
        with pool._borrow() if parallel else nullcontext():
            self._compatible(pool.target if parallel else None)
            if parallel and self.schedule.shared_packing:
                from .shared_launch import _StageBinary
                producer_ids = self._manifest['shared_preparation']['producers']
                ordered_ids = producer_ids + self._manifest['children']
                specs = self._shared_stages.producers + self._shared_stages.consumers
                loaded = {}
                for spec, key in zip(specs, ordered_ids):
                    entry = self._manifest['libraries'][key]
                    if key not in loaded:
                        loaded[key] = _StageBinary(spec, self._path(entry['library']), entry['artifact'])
                producers = tuple(loaded[k] for k in producer_ids)
                children = tuple(loaded[k] for k in self._manifest['children'])
                return ParallelExecutable(self.kernel, self.plan, children, pool, self.schedule,
                                          shared=(self._shared_stages, producers))
            kernels = dict(self._kernels)
            if parallel:
                from .diagnostics import merge_source_maps
                sources = {}
                for key, task in zip(self._manifest['children'], self.plan.tasks):
                    if task.kernel.has_sources:
                        source = task.kernel.source_map
                        sources[key] = merge_source_maps(sources[key], source) if key in sources else source
                for key, source in sources.items(): kernels[key] = kernels[key].with_sources(source)
            else:
                kernels[self._manifest['children'][0]] = self.kernel
            children = {}
            for key, entry in self._manifest['libraries'].items():
                children[key] = Executable(kernels[key], self._path(entry['library']), entry['artifact'])
            ordered = [children[key] for key in self._manifest['children']]
            if not parallel: return ordered[0]
            return ParallelExecutable(self.kernel, self.plan, ordered, pool, self.schedule)


def load_bundle(directory, *, pool=None):
    return OperatorBundle(directory).load(pool=pool)
