"""Synchronous ABI, specialization, source/LLVM builds and content-addressed cache."""

from contextlib import contextmanager
import ctypes
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import threading
import time

import numpy as np

from .codegen import CEmitter, LLVMEmitter
from .lowering import lower
from .schedule import Schedule
from .target import Target
from .diagnostics import diagnose
from .integer import INTEGER_OPS
from .output_layout import kernel_abi, strided_outputs, validate_output_view
from .compilation_reuse import reuse_emission


def file_hash(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(stream.read()).hexdigest()


def permits_inplace(kernel):
    pointwise = {"input", "constant", "arange", "add", "sub", "mul", "div", "fma", "lt", "gt", "le", "ge", "eq", "ne",
                 "select", "cast", "exp", "log", "sqrt", "tanh", "sin", "cos", "floor", "ceil", "trunc", "round_even", "abs",
                 "logical_and", "logical_or", "logical_xor", "logical_not"}
    return len(kernel.outputs) == 1 and all(node.op in pointwise | INTEGER_OPS for node in kernel.nodes)


@dataclass(frozen=True)
class Toolchain:
    compiler: str
    flags: tuple = ()

    @classmethod
    def discover(cls):
        path = shutil.which(os.environ.get("AKS_CC", "clang"))
        if not path: raise RuntimeError("Clang not found; set AKS_CC to a compatible Clang executable")
        gcc = os.environ.get("AKS_GCC_ROOT")
        flags = (f"--gcc-toolchain={gcc}",) if gcc else ()
        return cls(path, flags)

    def identity(self):
        from .toolchain_digest import compiler_digest
        path = str(Path(self.compiler).resolve(strict=True))
        version = subprocess.run([path, "--version"], check=True, capture_output=True, text=True, timeout=15).stdout
        triple = subprocess.run([path, *self.flags, "-dumpmachine"], check=True,
                                capture_output=True, text=True, timeout=15).stdout.strip()
        return {"compiler": path, "sha256": compiler_digest(path), "version": version,
                "triple": triple, "flags": list(self.flags)}


@contextmanager
def cache_lock(directory, timeout=300):
    import fcntl

    lock = directory.with_suffix(".lock")
    deadline = time.monotonic() + timeout
    try:
        stream = lock.open('a+b')
    except IsADirectoryError as error:
        raise IsADirectoryError(f"legacy cache lock directory: {lock}; use a fresh cache or remove "
                                "the directory after all older builders have stopped") from error
    # Keep the inode: unlinking it would let new callers lock a different file
    # while existing waiters still hold the original one. Exit closes the fd.
    with stream:
        while True:
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"cache build lock held: {lock}")
                time.sleep(min(.02, remaining))
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@dataclass(frozen=True, init=False)
class KernelArtifact:
    """Unloaded serial kernel, exportable without probing the build host."""

    kernel: object
    library: Path
    _metadata_text: str

    def __init__(self, kernel, library, metadata):
        object.__setattr__(self, 'kernel', kernel)
        object.__setattr__(self, 'library', Path(library))
        object.__setattr__(self, '_metadata_text', json.dumps(metadata, allow_nan=False))

    @property
    def metadata(self):
        return json.loads(self._metadata_text)

    @property
    def workspace_bytes(self):
        return self.metadata['metadata']['workspace_bytes']

    def export(self, destination):
        from .bundle import export_bundle
        return export_bundle(self, destination)


class Executable:
    """Loaded kernel; native calls include packing but never allocate workspace."""

    def __init__(self, kernel, library, metadata):
        from .access import validate_access_metadata
        validate_access_metadata(kernel, metadata['metadata'])
        if 'preparation_stage' in metadata.get('metadata', {}):
            raise ValueError('internal preparation stages are not standalone operators')
        if metadata['metadata'].get('internal_inputs'):
            raise ValueError('internal stage inputs require an owning execution plan')
        self.kernel, self.library, self.metadata = kernel, Path(library), metadata
        self._handle = ctypes.CDLL(str(self.library))
        self._call = self._handle.aks_kernel
        self._call.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
                               ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p]
        self._call.restype = ctypes.c_int
        self._resolver = getattr(self._handle, 'aks_resolve_kernel', None)
        if self._resolver is not None:
            self._resolver.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64]
            self._resolver.restype = ctypes.c_void_p
        self.workspace_bytes = metadata["metadata"]["workspace_bytes"]
        query = self._handle.aks_workspace_size
        query.argtypes, query.restype = [], ctypes.c_uint64
        if query() != self.workspace_bytes:
            raise RuntimeError("artifact workspace contract mismatch")
        demand = metadata['metadata'].get('workspace_demand')
        if demand is not None:
            from .workspace_demand import validate
            validate(demand, self.workspace_bytes)
        self._allocation_demand = None if demand is None else json.loads(json.dumps(demand))
        self._native_host_probe = None
        self._verified_pool_target = None

    def _bind_entry(self, strides):
        if self._resolver is None:
            return self
        address = self._resolver(strides, len(strides))
        if not address:
            raise ValueError('compiled layout entry rejected stride descriptors')
        from copy import copy
        bound = copy(self)
        bound._call = ctypes.CFUNCTYPE(ctypes.c_int, *self._call.argtypes)(address)
        return bound

    def _workspace_requirement(self, arrays, outputs):
        demand = getattr(self, '_allocation_demand', None)
        if demand is None:
            return self.workspace_bytes
        from .workspace_demand import required
        buffers = (*arrays, *outputs) if strided_outputs(self) else arrays
        strides = tuple(s // a.itemsize for a in buffers for s in a.strides)
        return required(demand, strides)

    def _check_target(self, current=None):
        requirements = self.metadata["metadata"].get("target")
        if requirements is not None:
            verified = getattr(self, '_verified_pool_target', None)
            if verified is not None and current is verified[0] and requirements == verified[1]:
                return
            pool_target = current
            if type(pool_target) is Target:
                from copy import copy
                requirements = dict(requirements, features=copy(requirements['features']))
            probe = getattr(self, '_native_host_probe', None)
            current = current or (probe() if probe is not None else Target.host())
            current.require(*requirements["features"])
            for field in ("sve_bits", "sme_bits"):
                if field in requirements and getattr(current, field) != requirements[field]:
                    raise ValueError(f"{field} differs from the compiled Arm schedule")
            if type(pool_target) is Target:
                # A pool's target is immutable. Metadata remains inspectable
                # and mutable, including edits to the feature list in place.
                self._verified_pool_target = current, requirements

    def __call__(self, *, outputs=None, workspace=None, **inputs):
        return self.prepare(outputs=outputs, workspace=workspace, **inputs)()

    def prepare(self, *, outputs=None, workspace=None, **inputs):
        """Validate and retain buffers for repeated synchronous or pool calls."""
        arrays, outputs, workspace = self._prepare_buffers(inputs, outputs, workspace)
        return PreparedCall(self, arrays, outputs, workspace)

    def native(self, compiler):
        """Bind checked calls using a compiler or exported NativeSupport."""
        return NativeExecutable(self, compiler)

    def prepare_transfer(self, memory_pool, *, outputs=None, placement=None, workspace=None, **inputs):
        from .transfer import PreparedTransfer
        return PreparedTransfer(self, memory_pool, outputs=outputs, placement=placement, workspace=workspace, **inputs)

    def _prepare_buffers(self, inputs, outputs, workspace, *, workspace_requirement=None):
        self._check_target()
        concrete = self.kernel.bind(inputs)
        if concrete.digest != self.kernel.digest: raise ValueError("specialization mismatch")
        arrays = [inputs[node.attr("name")] for node in self.kernel.inputs]
        if any(not a.flags.aligned for a in arrays): raise ValueError("unaligned input buffer is unsupported")
        from .source_memory import validate_bindings
        validate_bindings(self.kernel, inputs)
        if outputs is None:
            outputs = tuple(np.empty(n.shape, dtype=n.dtype.numpy_name) for n in self.kernel.outputs)
        else:
            outputs = tuple(outputs)
            if len(outputs) != len(self.kernel.outputs): raise ValueError("wrong output count")
            for array, node in zip(outputs, self.kernel.outputs):
                if not isinstance(array, np.ndarray) or array.shape != node.shape or array.dtype != np.dtype(node.dtype.numpy_name):
                    raise ValueError("output type or shape mismatch")
                if strided_outputs(self):
                    validate_output_view(array)
                elif not array.flags.c_contiguous or not array.flags.writeable or not array.flags.aligned:
                    raise ValueError("outputs must be aligned, writable and C-contiguous")
            for i, array in enumerate(outputs):
                if any(np.shares_memory(array, other) for other in outputs[:i]):
                    raise ValueError("outputs cannot alias each other")
                for input_index, other in enumerate(arrays):
                    if not np.shares_memory(array, other):
                        continue
                    identical = (array.ctypes.data == other.ctypes.data and array.shape == other.shape
                                 and array.dtype == other.dtype and array.strides == other.strides)
                    if not identical or not permits_inplace(self.kernel):
                        from .inplace_views import affine_reads, safe_alias
                        def layout(value):
                            return value.ctypes.data, value.shape, value.strides, value.itemsize
                        if not safe_alias(self.kernel, affine_reads(self.kernel), i, input_index,
                                          layout(other), layout(array)):
                            raise ValueError("input/output overlap lacks a pointwise dependency proof")
        for array in arrays:
            if any(s % array.itemsize for s in array.strides): raise ValueError("strides must be whole elements")
        requirement = workspace_requirement or getattr(self, '_workspace_requirement', None)
        workspace_bytes = self.workspace_bytes if requirement is None else requirement(arrays, outputs)
        if workspace is None:
            words = (workspace_bytes + 3) // 4
            if words:
                storage = np.empty(words * 4 + 63, dtype=np.uint8)
                offset = -storage.ctypes.data % 64
                workspace = np.ndarray((words,), dtype=np.float32, buffer=storage, offset=offset)
            else:
                workspace = np.empty(0, dtype=np.float32)
        if (not isinstance(workspace, np.ndarray) or not workspace.flags.c_contiguous
                or workspace.dtype.hasobject
                or not workspace.flags.writeable or workspace.ctypes.data % 4
                or workspace.nbytes < workspace_bytes):
            raise ValueError("workspace must be object-free, writable, contiguous, float-aligned and large enough")
        if any(np.shares_memory(workspace, other) for other in arrays + list(outputs)):
            raise ValueError("workspace cannot alias tensor buffers")
        return arrays, outputs, workspace


class PreparedCall:
    """Pinned Python ownership and ABI descriptors; buffers must not be resized."""

    def __init__(self, executable, arrays, outputs, workspace):
        self._executable = executable
        self._input_arrays, self._output_arrays, self._workspace = tuple(arrays), tuple(outputs), workspace
        self._buffers = (*self.inputs, *self.outputs, workspace)
        self._signatures = tuple(self._signature(a) for a in self._buffers)
        # The replay guard checks this same snapshot before using its pointers.
        pointers = tuple(signature[0] if type(array) is np.ndarray else array.ctypes.data
                         for array, signature in zip(self._buffers[:-1], self._signatures[:-1]))
        values = [s // a.itemsize for a in arrays for s in a.strides]
        if strided_outputs(executable):
            values += [s // a.itemsize for a in outputs for s in a.strides]
        self._strides = (ctypes.c_int64 * len(values))(*values)
        bind_entry = getattr(executable, '_bind_entry', None)
        if bind_entry is not None:
            self._executable = bind_entry(self._strides)
        self._inputs = (ctypes.c_void_p * len(arrays))(*pointers[:len(arrays)])
        self._outputs = (ctypes.c_void_p * len(outputs))(*pointers[len(arrays):])
        self._workspace_pointer = ctypes.c_void_p(self._signatures[-1][0]) if type(workspace) is np.ndarray else None
        self._lock = threading.Lock()
        self._native_dispatch = None

    @property
    def executable(self): return self._executable

    @property
    def inputs(self): return self._input_arrays

    @property
    def outputs(self): return self._output_arrays

    @property
    def workspace(self): return self._workspace

    @property
    def reads(self):
        if not hasattr(self.executable, 'kernel'): return self.inputs
        from .access import bound_accesses
        return bound_accesses(self.executable.kernel, self.inputs, self.outputs)[0]

    @property
    def writes(self):
        if not hasattr(self.executable, 'kernel'): return self.outputs
        from .access import bound_accesses
        return bound_accesses(self.executable.kernel, self.inputs, self.outputs)[1]

    @staticmethod
    def _signature(array):
        description = array.__array_interface__
        return (description['data'][0], description['shape'], array.strides, array.dtype,
                not description['data'][1], array.flags.aligned)

    def _validate(self, target=None):
        self.executable._check_target(target)
        if tuple(self._signature(a) for a in self._buffers) != self._signatures:
            raise ValueError("prepared-call buffer metadata changed; prepare a new call")

    @contextmanager
    def _claim(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("prepared call is already in use")
        try: yield
        finally: self._lock.release()

    def __call__(self):
        if not self._lock.acquire(False):
            raise RuntimeError("prepared call is already in use")
        try:
            self._validate()
            if self._native_dispatch is None:
                pointer = self._workspace_pointer
                if pointer is None:
                    pointer = ctypes.c_void_p(self.workspace.ctypes.data)
                result = self.executable._call(self._inputs, self._outputs, self._strides,
                                              pointer)
            else:
                result = self._native_dispatch()
            if result:
                if result >= 0x40000000:
                    from .assertions import raise_status
                    raise_status(self.executable.kernel, result)
                raise RuntimeError(f'kernel returned status {result}')
            return self.outputs
        finally:
            self._lock.release()


class _NativePreparedValidation:
    """Retained validation strategy, without changing the public call type."""

    def __init__(self, executable, binding, guard):
        self.executable, self._binding, self._guard = executable, binding, guard

    def __call__(self, target=None):
        executable = self.executable
        executable._check_target(target)
        kernel, function, workspace_bytes = self._binding
        if (executable.kernel is not kernel or executable._call is not function or
                executable.workspace_bytes != workspace_bytes):
            raise ValueError('native entry binding changed; prepare a new call')
        self._guard()


def _native_prepared_call(executable, arrays, outputs, workspace, compiler):
    call = PreparedCall(executable, arrays, outputs, workspace)
    return _enable_native_prepared(call, compiler)


def native_checks_available():
    import platform
    import sysconfig
    include = sysconfig.get_path('include')
    return (platform.system() == 'Linux' and platform.python_implementation() == 'CPython'
            and include and (Path(include) / 'Python.h').is_file())


def _automatic_native_prepared(call, compiler):
    """Retained NumPy calls use native checks when the host can build them."""
    if (type(call) is not PreparedCall or getattr(compiler, 'cache', None) is None
            or any(type(array) is not np.ndarray for array in call._buffers) or not native_checks_available()):
        return call
    return _enable_native_prepared(call, compiler)


def _enable_native_prepared(call, compiler):
    from .buffer_guard import prepare_native_guard, prepare_native_serial_dispatch, prepare_native_target_probe
    executable = call.executable
    binding = executable.kernel, executable._call, executable.workspace_bytes
    guard = prepare_native_guard(compiler, call._buffers)
    # Support loading can execute Python. Check the original pointer snapshot
    # before replacing validation; retain the exact PreparedCall integration ABI.
    call._validate()
    probe = prepare_native_target_probe(compiler)
    executable._native_host_probe = probe
    call._validate = _NativePreparedValidation(executable, binding, guard)
    call._native_dispatch = prepare_native_serial_dispatch(compiler, call)
    call._validate()
    return call


class NativeExecutable:
    """Opt-in ordinary entry; every invocation checks and owns its buffers."""

    def __init__(self, executable, compiler):
        from .buffer_guard import prepare_native_entry
        self._entry = prepare_native_entry(compiler, executable)
        self._executable = executable
        self._compiler = compiler

    @property
    def executable(self): return self._executable

    @property
    def kernel(self): return self.executable.kernel

    @property
    def library(self): return self.executable.library

    @property
    def metadata(self): return self.executable.metadata

    @property
    def workspace_bytes(self): return self.executable.workspace_bytes

    def __call__(self, *, outputs=None, workspace=None, **inputs):
        try:
            return self._entry(inputs, outputs, workspace, self.executable)
        except RuntimeError as error:
            from .assertions import assertion_messages, raise_status
            for status in assertion_messages(self.kernel):
                if str(error) == f'kernel returned status {status}':
                    raise_status(self.kernel, status)
            raise

    def prepare(self, *, outputs=None, workspace=None, **inputs):
        arrays, outputs, workspace = self.executable._prepare_buffers(inputs, outputs, workspace)
        if all(type(array) is np.ndarray for array in (*arrays, *outputs, workspace)):
            return _native_prepared_call(self.executable, arrays, outputs, workspace, self._compiler)
        return PreparedCall(self.executable, arrays, outputs, workspace)

    def prepare_transfer(self, memory_pool, *, outputs=None, placement=None, workspace=None, **inputs):
        return self.executable.prepare_transfer(memory_pool, outputs=outputs, placement=placement, workspace=workspace, **inputs)


class Compiler:
    def __init__(self, toolchain=None, cache_dir=None):
        self.toolchain = toolchain or Toolchain.discover()
        self.cache = Path(cache_dir or os.environ.get("AKS_CACHE_DIR", Path.home() / ".cache" / "aks"))
        self.cache.mkdir(parents=True, exist_ok=True)
        self.identity = self.toolchain.identity()
        from .candidate_plan_reuse import CandidatePlanCache
        self._candidate_plans = CandidatePlanCache()
        self._grouping_recipes = CandidatePlanCache()

    @diagnose('compilation', argument=1)
    def compile(self, kernel, *, backend="llvm", schedule=None, target=None):
        """Produce kernel artifacts without loading them or creating workers.

        Arm schedules require an explicit target and a native LX2 toolchain.
        Export with artifact.export(), then load on a compatible LX2 host.
        """
        schedule = schedule or Schedule()
        if schedule.matrix_engine in {'sve', 'sme'} and target is None:
            raise ValueError('unloaded Arm compilation requires an explicit target')
        if schedule.threads > 1:
            from .parallel import compile_parallel
            return compile_parallel(self, kernel, backend, schedule, target)
        source, _, metadata = self._source(kernel, backend, schedule, target)
        library, saved = self._build_artifact(source, backend, metadata)
        from .bundle import _elf
        system = _elf(library)
        if metadata['target'] is not None and system['machine'] != 'aarch64':
            raise ValueError('Arm kernel compilation did not produce an AArch64 library')
        return KernelArtifact(kernel, library, saved)

    def plan(self, kernel, *, target=None, schedule=None, policy=None, backend='llvm', workers=None,
             resources=None, register_lifetimes=False):
        """Describe blocks, tasks and composition storage without native compilation."""
        from .compiler_pipeline import plan_source, describe_execution, describe_composition
        from .compilation_reuse import compilation_scope
        from .resources import ExecutionResources
        if resources is not None:
            if not isinstance(resources, ExecutionResources):
                raise TypeError('resources must be ExecutionResources')
            if target is not None and target != resources.target:
                raise ValueError('target differs from execution resources')
            if workers is not None and (type(workers) is not int or workers != resources.workers):
                raise ValueError('workers differ from execution resources')
            if schedule is not None and schedule.threads > resources.workers:
                raise ValueError('schedule exceeds execution worker budget')
            target, workers = resources.target, resources.workers
        else:
            target = target or Target.host()
            workers = 1 if workers is None else workers
        context = resources or ExecutionResources(target, workers)
        with compilation_scope(self, lowering=True, resources=context):
            selected, composition = plan_source(kernel, self, target, backend, schedule,
                allow_host_queries=False, policy=policy, workers=workers, resources=resources)
            if composition is not None:
                result = describe_composition(self, composition, register_lifetimes=register_lifetimes)
            else:
                result = describe_execution(self, kernel, selected, target, backend,
                                            register_lifetimes=register_lifetimes)
        if resources is not None:
            result['execution_resources'] = resources.to_dict()
        return result

    @diagnose('compilation inspection', argument=1)
    def inspect(self, kernel, *, backend="llvm", schedule=None, target=None):
        """Lower and emit without compiling, loading libraries or allocating workspace.

        Parallel workspace includes every task's aligned private region, even
        when equal-shaped tasks share one generated child. This does not test
        toolchain acceptance of emitted code or measure execution latency.
        """
        schedule = schedule or Schedule()
        if schedule.shared_packing:
            from .shared_launch import shared_source_records
            stages, records = shared_source_records(self, kernel, backend, schedule, target or Target.host())
            unique = {hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest(): (s, m)
                      for s, _, m in records}
            return CompilationEstimate(stages.plan.to_dict()['workspace_bytes'],
                sum(len(s.encode()) for s, _ in unique.values()), len(records), len(unique),
                tuple(m['source_sha256'] for _, m in unique.values()))
        if schedule.threads == 1:
            source, _, metadata = self._source(kernel, backend, schedule, target)
            return CompilationEstimate(metadata['workspace_bytes'], len(source.encode()),
                                       1, 1, (metadata['source_sha256'],))
        from .partition import partition
        plan = partition(kernel, schedule)
        serial = schedule.child_schedule()
        estimates = {}
        sizes = []
        for task in plan.tasks:
            key = task.kernel.digest
            if key not in estimates:
                estimates[key] = self.inspect(task.kernel, backend=backend, schedule=serial, target=target)
            sizes.append(estimates[key].workspace_bytes)
        _, workspace = workspace_layout(sizes)
        return CompilationEstimate(workspace, sum(e.source_bytes for e in estimates.values()),
            len(plan.tasks), len(estimates), tuple(h for e in estimates.values() for h in e.source_hashes))

    def _validate_arm_toolchain(self):
        if "aarch64" not in self.identity["triple"]:
            raise ValueError("SME compilation requires an AArch64 toolchain")
        if "BiSheng" not in self.identity["version"] or "17.0.6" not in self.identity["version"]:
            raise NotImplementedError("SME intrinsic/ABI contract currently verified only for BiSheng LLVM 17.0.6")

    @reuse_emission('ordinary')
    def _source(self, kernel, backend, schedule, target):
        if backend not in {"llvm", "c"}: raise ValueError("backend must be llvm or c")
        prepared = None
        if schedule.matrix_engine in {"sme", "sve"}:
            from .compilation_reuse import arm_program, arm_emitter, remember_emission_program
            target = target or Target.host()
            self._validate_arm_toolchain()
            program = arm_program(self, kernel, backend, schedule, target)
            emitter = arm_emitter(backend, schedule.matrix_engine)
            prepared = emitter.prepare_program(program)
            source = emitter.emit_prepared(prepared)
        else:
            program = lower(kernel, schedule)
            source = (LLVMEmitter() if backend == "llvm" else CEmitter()).emit(program)
        metadata = self._source_metadata(program, backend, target, source, kernel=kernel)
        if prepared is not None and getattr(emitter, '_extracted_vector_phases', False):
            remember_emission_program(self,kernel,backend,schedule,target,prepared)
        return source, metadata['flags'], metadata

    def _source_metadata(self, program, backend, target, source, *, kernel=None):
        """Describe an already-lowered program without re-lowering or emitting it."""
        if backend not in {"llvm", "c"}: raise ValueError("backend must be llvm or c")
        ordinary = kernel is not None
        kernel, schedule = program.kernel if kernel is None else kernel, program.schedule
        flags = ["-O3", "-shared", "-fPIC", "-ffp-contract=off"]
        if backend == 'c' and schedule.workspace_reuse:
            # Reused raw storage can hold different types in successive lifetimes.
            flags.append('-fno-strict-aliasing')
        requirements = None
        if schedule.matrix_engine in {"sme", "sve"}:
            self._validate_arm_toolchain()
            if target is None:
                raise ValueError('lowered Arm program requires its concrete target')
            if schedule.matrix_engine == "sme":
                flags += ["-march=armv9-a+sme", "-rtlib=compiler-rt", "-Werror=undefined-arm-streaming"]
                integer = any(node.op in {"matmul", "batched_matmul", "block_scaled_matmul"} and node.args[0].dtype.value == "i8"
                              for node in program.kernel.nodes)
                half = any(node.op in ('matmul', 'batched_matmul') and node.args[0].dtype.value == 'f16' for node in program.kernel.nodes)
                bfloat = any(node.op in ('matmul', 'batched_matmul') and node.args[0].dtype.value == 'bf16' for node in program.kernel.nodes)
                double = any(node.op in ('matmul', 'batched_matmul') and node.args[0].dtype.value == 'f64' for node in program.kernel.nodes)
                from .region_sme import matrix_features
                double = double or 'sme-f64f64' in matrix_features(program)
                datatype = 'sme-f64f64' if double else ('sme-b16f32' if bfloat else ("sme-i8i32" if integer else ('sme-f16f32' if half else "sme-f32f32")))
                if double:
                    flags.append('-march=armv9-a+sme+sme-f64f64')
                requirements = {"features": ["sme", "sve", "sve2", datatype], "sme_bits": target.sme_bits}
                if double:
                    requirements['sve_bits'] = target.sve_bits
                widened_bfloat = not (integer or half or bfloat) and any(
                    node.op == 'cast' and node.dtype.value == 'f32'
                    and node.args[0].dtype.value == 'bf16' for node in program.kernel.nodes)
                if widened_bfloat:
                    requirements['sve_bits'] = target.sve_bits
                if bfloat and schedule.bf16_mode == 'strict':
                    from .region_sme import matrix_features
                    requirements['features'] = ['sme', 'sve', 'sve2', *matrix_features(program)]
                    # Exact widening uses nonstreaming SVE during preparation.
                    requirements['sve_bits'] = target.sve_bits
                if program.sve_bits is not None:
                    from .region_sme import matrix_features
                    requirements['features'] = ['sme', 'sve', 'sve2', *matrix_features(program)]
                    if program.sve_bits != target.sve_bits:
                        raise ValueError('lowered SVE length differs from its runtime target')
                    requirements['sve_bits'] = program.sve_bits
                from .region_sme import matrix_features
                if 'sme-fa64' in matrix_features(program):
                    target.require('sme-fa64')
                    requirements['features'].append('sme-fa64')
                    flags.append('-march=armv9-a+sme+sme-f64f64+sme-fa64')
            else:
                flags += ["-march=armv8-a+sve"]
                if program.sve_bits is not None and program.sve_bits != target.sve_bits:
                    raise ValueError('lowered SVE length differs from its runtime target')
                if backend == 'c':
                    from .sve_vector_length import c_flags
                    flags += c_flags(program)
                requirements = {"features": ["sve"], "sve_bits": target.sve_bits}
        from .compiler_workarounds import mixed_width_workspace_flags
        flags += mixed_width_workspace_flags(program, self.identity)
        from .scoped_math import bounded_math
        relaxed = schedule.math_mode == 'fast' and not bounded_math(kernel)
        if relaxed: flags.append("-ffast-math")
        metadata = {"abi": kernel_abi(schedule), "backend": backend, "kernel": kernel.to_dict(include_sources=False),
                    "schedule": schedule.to_dict(), "toolchain": self.identity,
                    "source_sha256": hashlib.sha256(source.encode()).hexdigest(), "flags": flags,
                    "target": requirements, "workspace_bytes": program.workspace_bytes}
        if program.execution_resources is not None:
            metadata['execution_resources'] = program.execution_resources.to_dict()
        if 0 < program.workspace_bytes <= 1024:
            from .loop_predicates import walk
            # A private constant-sized allocation lets the native compiler promote
            # loop-carried state after the leaf is inlined into its host worker.
            if any(ins.op == 'while' or ins.op.startswith('pair64_') for ins in walk(program.body)):
                metadata['worker_stack_workspace'] = True
        if backend == 'llvm' and '@__aks_sve_powf' in source:
            from .sve_pow import source as pow_source
            from .sve_fractional_pow import constants
            values = constants(program)
            if values:
                metadata['sve_pow_constants'] = values
            metadata['sve_pow_sha256'] = hashlib.sha256(pow_source(values).encode()).hexdigest()
            linker = Path(self.identity.get('compiler', self.toolchain.compiler)).with_name('ld.lld')
            explicit_link = any(flag.startswith(('-flto', '-fno-lto', '-fuse-ld='))
                                for flag in self.toolchain.flags)
            if (schedule.matrix_engine == 'sve' and schedule.math_mode == 'strict'
                    and not explicit_link and linker.is_file()):
                # Keep the ordinary vector math visible to the LLVM optimizer.
                flags += ['-flto', '-fuse-ld=' + str(linker)]
                info = linker.stat()
                metadata['sve_pow_linker'] = {'path': str(linker), 'size': info.st_size,
                                            'mtime_ns': info.st_mtime_ns}
        if relaxed:
            # Fast-math startup objects may change the loading thread's FPCR.
            # Apply relaxed optimization when compiling, not when linking a DSO.
            metadata['link_flags'] = [flag for flag in flags if flag != '-ffast-math'] + ['-fno-fast-math']
        from .access import access_metadata
        metadata.update(access_metadata(kernel))
        if program.workspace_plan is not None: metadata['workspace_plan'] = program.workspace_plan
        if program.region_plan is not None: metadata['region_plan'] = program.region_plan
        if program.block_plan is not None: metadata['block_plan'] = program.block_plan
        if program.internal_inputs:
            from .internal_inputs import metadata as internal_metadata
            metadata['internal_inputs'] = internal_metadata(program)
        from .workspace_demand import analyze
        demand = analyze(program) if ordinary else None
        if demand is not None: metadata['workspace_demand'] = demand
        return metadata

    def inspect_gemm_execution(self, kernel, *, schedule, target, backend="llvm", include_sources=True):
        """Inspect GEMM tasks; optionally omit source emission and identity checks."""
        from .execution_profile import inspect_gemm_execution
        return inspect_gemm_execution(self, kernel, backend=backend, schedule=schedule, target=target,
                                      include_sources=include_sources)

    def inspect_gemm_work(self, kernel, *, schedule, target, backend="llvm", include_sources=True):
        """Inspect lowered SME work and static worker assignments without compiling."""
        from .work_profile import inspect_gemm_work
        return inspect_gemm_work(self, kernel, backend=backend, schedule=schedule, target=target,
                                 include_sources=include_sources)

    def inspect_group(self, group, *, schedules=None, backend="llvm", target=None, workers=None):
        """Inspect heterogeneous members and their aligned shared workspace budget."""
        from .group import inspect_group
        return inspect_group(self, group, schedules=schedules, backend=backend, target=target, workers=workers)

    def build_group(self, group, *, pool, schedules=None, backend="llvm", target=None, workspace_limit=None):
        """Compile heterogeneous expressions for one existing native pool."""
        from .group import build_group
        return build_group(self, group, schedules=schedules, backend=backend, target=target,
                           pool=pool, workspace_limit=workspace_limit)

    def inspect_preparation(self, kernel, *, schedule, target=None):
        """Analyze per-launch sharing without compiling or enabling execution.

        This is an exact-domain preparation plan, not an estimate of speedup.
        The returned plan is not yet an executable scheduling policy.
        """
        from .partition import partition
        from .preparation import plan_preparations
        from .shared_launch import lower_tasks
        if schedule.matrix_engine not in {'sme', 'sve'}:
            raise ValueError('preparation analysis requires an Arm vector/matrix schedule')
        target = target or Target.host()
        plan = partition(kernel, schedule)
        programs = lower_tasks(plan, schedule, target)
        return plan_preparations(plan, programs)

    @diagnose('compilation', argument=1)
    def build(self, kernel, *, backend="llvm", schedule=None, target=None, pool=None, call_mode="python"):
        if platform.system() != "Linux":
            raise NotImplementedError("native ABI currently verified on Linux only; Apple/Windows gates remain open")
        if backend not in {"llvm", "c"}: raise ValueError("backend must be llvm or c")
        if call_mode not in {"python", "native"}: raise ValueError("call_mode must be python or native")
        schedule = schedule or Schedule()
        if schedule.threads > 1 and any(node.op == 'buffer_input' for node in kernel.inputs):
            raise NotImplementedError('reference kernels require explicit parallel sharing, not output partitioning')
        if schedule.threads > 1:
            if call_mode != "python":
                raise ValueError("native ordinary entry requires a serial schedule; parallel plans use prepare_launch")
            from .parallel import build_parallel
            return build_parallel(self, kernel, backend, schedule, target, pool)
        if pool is not None:
            raise ValueError("pool requires a multi-thread schedule")
        source, flags, metadata = self._source(kernel, backend, schedule, target)
        library, saved = self._build_artifact(source, backend, metadata)
        executable = Executable(kernel, library, saved)
        return executable.native(self) if call_mode == "native" else executable

    def _build_artifact(self, source, backend, metadata):
        """Build a checked source artifact; semantic wrappers are chosen by caller."""
        from .artifact_reuse import copy_artifact, remember_artifact
        flags = metadata['flags']
        key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        directory = self.cache / key
        with cache_lock(directory):
            library = directory / "kernel.so"
            manifest = directory / "artifact.json"
            valid = False
            if library.is_file() and manifest.is_file():
                try:
                    saved = json.loads(manifest.read_text())
                    valid = saved["metadata"] == metadata and saved["library_sha256"] == file_hash(library)
                except (KeyError, ValueError):
                    valid = False
            if not valid:
                directory.mkdir(exist_ok=True)
                suffix = ".ll" if backend == "llvm" else ".c"
                # Generated artifacts are emitted by the compiler, not edited source files.
                source_path = directory / ("kernel" + suffix)
                source_path.write_text(source, encoding="utf-8")
                with tempfile.TemporaryDirectory(prefix="build-", dir=directory) as temp:
                    product = Path(temp) / "kernel.so"
                    command = [self.identity["compiler"], *self.toolchain.flags, *flags,
                               "-x", "ir" if backend == "llvm" else "c", str(source_path),
                               "-lm", "-o", str(product)]
                    commands = [command]
                    if 'sve_pow_sha256' in metadata:
                        from .sve_pow import source as pow_source
                        helper = directory / 'sve-pow.c'
                        helper.write_text(pow_source(metadata.get('sve_pow_constants', ())), encoding='utf-8')
                        command[-3:-3] = ['-x', 'c', str(helper)]
                    if 'link_flags' in metadata:
                        object_path = Path(temp) / 'kernel.o'
                        compile_command = [self.identity['compiler'], *self.toolchain.flags,
                            *(flag for flag in flags if flag != '-shared'), '-c',
                            '-x', 'ir' if backend == 'llvm' else 'c', str(source_path), '-o', str(object_path)]
                        command = [self.identity['compiler'], *self.toolchain.flags,
                            *metadata['link_flags'], str(object_path), '-lm', '-o', str(product)]
                        commands = [compile_command, command]
                        if 'sve_pow_sha256' in metadata:
                            helper_object = Path(temp) / 'sve-pow.o'
                            commands.insert(0, [self.identity['compiler'], *self.toolchain.flags,
                                '-O3', '-fPIC', '-march=armv8-a+sve', '-ffp-contract=off',
                                '-c', str(helper), '-o', str(helper_object)])
                            command[-3:-3] = [str(helper_object)]
                    started = time.monotonic()
                    reused = copy_artifact(self, source, backend, metadata, product)
                    if reused is None:
                        logs = []
                        for build_command in commands:
                            result = subprocess.run(build_command, capture_output=True, text=True, timeout=120)
                            logs.append(result.stdout + result.stderr)
                            (directory / "build.log").write_text(''.join(logs))
                            if result.returncode:
                                raise RuntimeError(f"kernel compilation failed: {result.stderr}\nSource: {source_path}")
                    else:
                        (directory / "build.log").write_text('Reused verified native artifact: '+reused['source_artifact']+'\n')
                    digest = file_hash(product)
                    os.replace(product, library)
                    saved = {"metadata": metadata, "library_sha256": digest, "command": command,
                             "compile_seconds": time.monotonic() - started}
                    if 'link_flags' in metadata:
                        saved['commands'] = commands if reused is None else reused['commands']
                    if reused is not None:
                        saved.update(command=reused['command'], compile_seconds=0,
                            build_reuse=dict(version=1, source_artifact=reused['source_artifact'],
                                             copy_seconds=time.monotonic()-started))
                    staged = Path(temp) / "artifact.json"
                    staged.write_text(json.dumps(saved, indent=2), encoding="utf-8")
                    os.replace(staged, manifest)
            remember_artifact(self, source, backend, metadata, library, saved)
        return library, saved


def workspace_layout(sizes):
    offsets, total = [], 0
    for size in sizes:
        offsets.append(total)
        total += (size + 63) // 64 * 64
    return tuple(offsets), total


@dataclass(frozen=True)
class CompilationEstimate:
    workspace_bytes: int
    source_bytes: int
    task_count: int
    unique_kernels: int
    source_hashes: tuple

    def __post_init__(self):
        for name in ('workspace_bytes', 'source_bytes', 'task_count', 'unique_kernels'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError('compilation resource counts must be nonnegative integers')
        if not 1 <= self.unique_kernels <= self.task_count or self.source_bytes < 1:
            raise ValueError('invalid compilation resource counts')
        object.__setattr__(self, 'source_hashes', tuple(self.source_hashes))
        if len(self.source_hashes) != self.unique_kernels or any(
            not isinstance(h, str) or len(h) != 64 or any(c not in '0123456789abcdef' for c in h)
            for h in self.source_hashes):
            raise ValueError('invalid generated source hashes')

    def to_dict(self):
        result = asdict(self)
        result['source_hashes'] = list(self.source_hashes)
        return result


class JITKernel:
    def __init__(self, kernel, *, backend="llvm", schedule=None, compiler=None, pool=None, call_mode="python"):
        if call_mode not in {"python", "native"}: raise ValueError("call_mode must be python or native")
        self.kernel, self.backend = kernel, backend
        self.schedule, self.compiler = schedule or Schedule(), compiler or Compiler()
        self.specializations = {}
        self._specialization_keys = {}
        self.pool = pool
        self.call_mode = call_mode

    def __call__(self, *, outputs=None, workspace=None, **inputs):
        bindings = self.kernel.input_bindings(inputs)
        signature = self.kernel, tuple(bindings.items())
        key = self._specialization_keys.get(signature)
        if key is None or key not in self.specializations:
            concrete = self.kernel if self.kernel.is_concrete else self.kernel.specialize(bindings)
            key = concrete.digest
            if key not in self.specializations:
                self.specializations[key] = self.compiler.build(concrete, backend=self.backend,
                    schedule=self.schedule, **({"pool": self.pool} if self.pool is not None else {}),
                    **({"call_mode": self.call_mode} if self.call_mode != "python" else {}))
            self._specialization_keys[signature] = key
        return self.specializations[key](outputs=outputs, workspace=workspace, **inputs)
