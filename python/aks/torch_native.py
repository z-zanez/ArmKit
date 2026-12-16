"""Explicit, optional native Tensor entry and compiler-free runtime deployment.

Artifacts contain executable native code: load only trusted, immutable bundles.
Hashes detect corruption, not an attacker who can replace the manifest as well.
"""

import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile

from .runtime import cache_lock, file_hash
from .assertions import assertion_messages
from .tensor_plan import affine_view, binding_view


def _compatibility():
    import torch
    source = Path(__file__).parent / 'native/torch_entry.cpp'
    return dict(format=1, system=platform.system(), machine=platform.machine(),
                python=sys.version, soabi=sysconfig.get_config_var('SOABI'),
                torch=str(torch.__version__), cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI),
                source=file_hash(source), pool_header=file_hash(source.with_name('pool.h')),
                graph_header=file_hash(source.with_name('graph.h')),
                grid_slots_header=file_hash(source.with_name('grid_slots.h')),
                graph_sequence_header=file_hash(source.with_name('graph_sequence.h')),
                shared_tensor_header=file_hash(source.with_name('torch_shared_grid.h')),
                choice_header=file_hash(source.with_name('plan_choice.h')))


def _load(directory):
    directory = Path(directory)
    manifest = json.loads((directory/'artifact.json').read_text())
    if manifest['compatibility'] != _compatibility():
        raise ValueError('native Tensor runtime compatibility mismatch')
    name = '_aks_torch_entry' + sysconfig.get_config_var('EXT_SUFFIX')
    if manifest['library'] != name or file_hash(directory/name) != manifest['sha256']:
        raise ValueError('native Tensor runtime library identity mismatch')
    spec = importlib.util.spec_from_file_location('_aks_torch_entry', directory/name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, manifest


class NativeTorchRuntime:
    """Build explicitly once, or load an exported runtime with no compiler."""

    def __init__(self, *, compiler):
        import torch
        compatibility = _compatibility()
        if compatibility['system'] != 'Linux' or platform.python_implementation() != 'CPython':
            raise NotImplementedError('native Tensor entry requires Linux CPython')
        source = Path(__file__).parent/'native/torch_entry.cpp'
        torch_root = Path(torch.__file__).parent
        identity = dict(compatibility=compatibility, compiler=compiler.identity,
                        torch_root=str(torch_root))
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        directory = compiler.cache/('torch-entry-'+key)
        with cache_lock(directory):
            directory.mkdir(exist_ok=True)
            if not (directory/'artifact.json').exists():
                name = '_aks_torch_entry'+sysconfig.get_config_var('EXT_SUFFIX')
                with tempfile.TemporaryDirectory(dir=directory, prefix='build-') as temp:
                    product = Path(temp)/name
                    includes = [sysconfig.get_path('include'), torch_root/'include',
                                torch_root/'include/torch/csrc/api/include']
                    command = [compiler.identity['compiler'], *compiler.toolchain.flags,
                        '-std=c++17', '-O3', '-shared', '-fPIC',
                        f'-D_GLIBCXX_USE_CXX11_ABI={int(compatibility["cxx11_abi"])}',
                        *(f'-I{p}' for p in includes), str(source),
                        f'-L{torch_root / "lib"}', '-ltorch_python', '-ltorch_cpu', '-lc10', '-lstdc++',
                        f'-Wl,-rpath,{torch_root / "lib"}', '-o', str(product)]
                    if os.environ.get('AKS_GCC_ROOT'):
                        command.append(f'-Wl,-rpath,{Path(os.environ["AKS_GCC_ROOT"]) / "lib64"}')
                    result = subprocess.run(command, capture_output=True, text=True, timeout=300)
                    (directory/'build.log').write_text(result.stdout+result.stderr)
                    if result.returncode:
                        raise RuntimeError('native Tensor entry compilation failed: '+result.stderr)
                    manifest = dict(compatibility=compatibility, library=name, sha256=file_hash(product),
                                    build=identity, command=command)
                    os.replace(product, directory/name)
                    staged = Path(temp)/'artifact.json'
                    staged.write_text(json.dumps(manifest, indent=2))
                    os.replace(staged, directory/'artifact.json')
        self.directory, self._pid = directory, os.getpid()
        self._module, self.manifest = _load(directory)

    @classmethod
    def load(cls, directory):
        result = cls.__new__(cls)
        result.directory, result._pid = Path(directory), os.getpid()
        result._module, result.manifest = _load(directory)
        return result

    def _check_process(self):
        if os.getpid() != self._pid:
            raise RuntimeError('create a native Tensor runtime in the child process')

    def export(self, directory):
        self._check_process()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        for name in ('artifact.json', self.manifest['library']):
            shutil.copyfile(self.directory/name, directory/name)
        _load(directory)
        return directory

    def bind(self, executable):
        from .plan_choice import ChoiceExecutable
        if type(executable) is ChoiceExecutable:
            self._check_process()
            with executable.pool._borrow():
                branches = tuple(self.bind(branch) for branch in executable.branches)
                pointer = lambda function: ctypes.cast(function, ctypes.c_void_p).value
                capsule = self._module.make_choice(tuple(branch.capsule for branch in branches),
                    executable.selector.to_dict(), executable.pool._pointer.value, (executable, branches),
                    pointer(executable.pool._handle.aks_pool_view_create),
                    pointer(executable.pool._handle.aks_pool_destroy))
            return _BoundEntry(self, executable, executable.pool, capsule)
        from .source_grid import CompiledGrid
        if type(executable) is CompiledGrid:
            from .jit import _owner_scope
            from .grid_tensor_plan import grid_spec
            from .pool import _Task, _Result, _GraphNode
            self._check_process()
            layout = lambda t: [ctypes.sizeof(t), *[getattr(t, n).offset for n, _ in t._fields_]]
            if (self._module.pool_layout() != layout(_Task) + layout(_Result)
                    or self._module.graph_layout() != layout(_GraphNode)):
                raise RuntimeError('native Tensor grid ABI mismatch')
            with _owner_scope(executable.function):
                spec, pool = grid_spec(executable)
                capsule = self._module.make_entry(spec, executable)
            return _BoundEntry(self, executable, pool, capsule)
        from .parallel import ParallelExecutable
        from .runtime import Executable
        from .pool import _Task, _Result, _Stage, policy_code
        self._check_process()
        if type(executable) not in (Executable, ParallelExecutable) or not executable.kernel.is_concrete:
            raise TypeError('native Tensor entry requires a concrete compiled executable')
        from .access import input_accesses, validate_access_metadata
        accesses = input_accesses(executable.kernel)
        if any(r.reference for r in accesses):
            if type(executable) is ParallelExecutable:
                raise NotImplementedError('reference Tensor kernels require a serial executable')
            validate_access_metadata(executable.kernel, executable.metadata['metadata'])
        shared = type(executable) is ParallelExecutable and executable.schedule.shared_packing
        layout = [ctypes.sizeof(_Task), *[getattr(_Task,n).offset for n,_ in _Task._fields_],
                  ctypes.sizeof(_Result), *[getattr(_Result,n).offset for n,_ in _Result._fields_]]
        if self._module.pool_layout() != layout:
            raise RuntimeError('native Tensor pool ABI mismatch')
        if shared:
            stage_layout = [ctypes.sizeof(_Stage), *[getattr(_Stage,n).offset for n,_ in _Stage._fields_]]
            if self._module.stage_layout() != stage_layout:
                raise RuntimeError('native Tensor stage ABI mismatch')
        kernel = executable.kernel
        names = tuple(n.attr('name') for n in kernel.inputs)
        contract = lambda n: dict(dtype=n.dtype.value, shape=list(n.shape))
        spec = dict(inputs=[contract(n) for n in kernel.inputs], outputs=[contract(n) for n in kernel.outputs],
                    workspace=executable.workspace_bytes, tasks=[], policy=0, pool=0, run=0)
        for row, access in zip(spec['inputs'], accesses):
            if access.reference:
                row.update(reference=True, read=access.read, write=access.write)
        pointer = lambda f: ctypes.cast(f, ctypes.c_void_p).value
        if type(executable) is Executable:
            spec['tasks'].append(dict(function=pointer(executable._call),
                assertions=assertion_messages(kernel),
                inputs=[affine_view(n,names) for n in kernel.inputs], outputs=[0]*len(kernel.outputs),
                workspace=0, output_strides=executable.metadata['metadata'].get('abi', 2) == 3,
                target=executable.metadata['metadata'].get('target') or {}))
            pool = None
        else:
            pool = executable.pool
            with pool._borrow():
                spec.update(pool=pool._pointer.value,
                            policy=policy_code(executable.schedule.task_policy))
                if shared:
                    stages, producers = executable._shared
                    spec.update(run_stages=pointer(pool._handle.aks_pool_run_stages),
                                stages=[len(producers), len(executable.children)])
                    entries = [(executable.plan.tasks[s.task], child, 0)
                               for s, child in zip(stages.producers + stages.consumers,
                                                   executable.artifact_children)]
                else:
                    spec['run'] = pointer(pool._handle.aks_pool_run)
                    entries = zip(executable.plan.tasks, executable.children, executable.workspace_offsets)
            for task, child, offset in entries:
                bindings = {b.name:b for b in task.bindings}
                views = [binding_view(bindings[n.attr('name')],names) for n in child.kernel.inputs]
                if any(tuple(v['shape']) != n.shape for v,n in zip(views,child.kernel.inputs)):
                    raise ValueError('native Tensor task shape mismatch')
                spec['tasks'].append(dict(function=pointer(child._call), inputs=views,
                    assertions=assertion_messages(child.kernel),
                    outputs=[executable.plan.output_offset(n.shape, task) for n in kernel.outputs],
                    workspace=offset, output_strides=child.metadata['metadata'].get('abi', 2) == 3,
                    target=child.metadata['metadata'].get('target') or {}))
        capsule = self._module.make_entry(spec, executable)
        return _BoundEntry(self, executable, pool, capsule)


class _BoundEntry:
    def __init__(self, runtime, executable, pool, capsule):
        self.runtime, self.executable, self.pool, self.capsule = runtime, executable, pool, capsule

    def __call__(self, inputs, workspace, *, _track_mutation=True):
        from .jit import _owner_scope
        self.runtime._check_process()
        options = () if _track_mutation else (False,)
        with _owner_scope(getattr(self.executable, 'function', None)):
            if self.pool is None:
                return self.runtime._module.call(self.capsule, inputs, workspace, *options)
            with self.pool._borrow():
                return self.runtime._module.call(self.capsule, inputs, workspace, *options)
