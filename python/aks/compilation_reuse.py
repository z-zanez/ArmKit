"""Scoped source reuse during discovery, resource inspection and construction."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field, is_dataclass, replace
from enum import Enum
from functools import wraps
from .region_validation import validation_scope
import json
import os
import sys
import threading


_ACTIVE = ContextVar('aks_compilation_reuse', default=None)
_GRID_SOURCE = ContextVar('aks_grid_build_source', default=None)
_INHERIT_RESOURCES = object()


@dataclass
class _Scope:
    compiler: object
    thread: int
    values: dict = field(default_factory=dict)
    active: bool = True
    max_entries: int | None = None
    lowering: bool = False
    replay: object = None
    frontiers: object = None
    preparation: bool = False


def _retained_size(value, limit):
    """Conservative transitive Python storage bound; unknown objects are not cached."""
    pending, seen, size = [value], set(), 0
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        size += sys.getsizeof(item)
        if size > limit:
            return None
        if type(item) in (str, bytes, int, float, bool, type(None)) or isinstance(item, Enum):
            continue
        if type(item) is dict:
            pending.extend(item.keys())
            pending.extend(item.values())
        elif type(item) in (tuple, list, set, frozenset):
            pending.extend(item)
        elif is_dataclass(item) and not isinstance(item, type) and hasattr(item, '__dict__'):
            pending.append(vars(item))
        else:
            return None
    return size


@dataclass
class _EmissionReplay:
    compiler: object
    max_entries: int = 32
    max_bytes: int = 16 << 20
    values: dict = field(default_factory=dict)
    retained_bytes: int = 0
    thread: int = field(default_factory=threading.get_ident)
    process: int = field(default_factory=os.getpid)
    active: bool = True
    collecting: bool = True
    ordinary_only: bool = False

    def valid(self, compiler):
        return (self.active and compiler is self.compiler and self.thread == threading.get_ident()
                and self.process == os.getpid())

    def remember(self, key, value):
        if not self.valid(self.compiler) or not self.collecting or key in self.values:
            return
        if self.ordinary_only and key[0] != 'ordinary':
            return
        if len(self.values) >= self.max_entries:
            return
        # Charge each entry independently, including graph objects shared by entries.
        # The extra allowance covers the outer dictionary's per-entry storage.
        size = _retained_size((key, value), self.max_bytes - self.retained_bytes - 256)
        if size is not None:
            self.values[key] = value
            self.retained_bytes += size + 256

    def close(self):
        self.active = False
        self.values.clear()
        self.retained_bytes = 0


@contextmanager
def emission_replay_scope(compiler, *, enabled=True):
    from .runtime import Compiler
    state = _EmissionReplay(compiler) if enabled and type(compiler) is Compiler else None
    try:
        yield state
    finally:
        if state is not None:
            state.close()


@contextmanager
def grid_source_replay(compiler):
    """Carry only ordinary emitted source from a tile search into its caller's build."""
    state = _EmissionReplay(compiler, ordinary_only=True)
    token = _GRID_SOURCE.set(state)
    try:
        yield state
    finally:
        _GRID_SOURCE.reset(token)
        state.close()


def active_scope(compiler):
    state = _ACTIVE.get()
    return (state if state is not None and state.active and state.compiler is compiler
            and state.thread == threading.get_ident() else None)


@contextmanager
def compilation_scope(compiler, *, enabled=True, max_entries=None, lowering=False, replay=None,
                      preparation=False, resources=_INHERIT_RESOURCES):
    from .resources import compilation_resources
    context = (nullcontext() if resources is _INHERIT_RESOURCES
               else compilation_resources(resources))
    with context, _reuse_scope(compiler, enabled=enabled, max_entries=max_entries,
                              lowering=lowering, replay=replay, preparation=preparation):
        yield


@contextmanager
def _reuse_scope(compiler, *, enabled, max_entries, lowering, replay, preparation):
    from .runtime import Compiler

    if max_entries is not None and (type(max_entries) is not int or max_entries < 1):
        raise ValueError('compilation reuse max_entries must be a positive integer or None')
    if not enabled or type(compiler) is not Compiler:
        yield
        return
    if replay is None:
        replay = _GRID_SOURCE.get()
    if replay is not None and not replay.valid(compiler):
        replay = None
    state = _Scope(compiler, threading.get_ident(), max_entries=max_entries, lowering=lowering,
                   replay=replay, preparation=preparation)
    token = _ACTIVE.set(state)
    try:
        with validation_scope():
            yield
    finally:
        state.active = False
        state.values.clear()
        if state.frontiers is not None:
            state.frontiers.close()
        _ACTIVE.reset(token)


def reuse_emission(kind, *, clone=deepcopy):
    def decorate(function):
        @wraps(function)
        def call(compiler, kernel, backend, schedule, target):
            active = active_scope(compiler)
            if active is None or (kind == 'arm-program' and not active.lowering):
                return function(compiler, kernel, backend, schedule, target)
            if target is None and schedule.matrix_engine in ('sve', 'sme'):
                from .target import Target
                target = Target.host()
            key = (kind, kernel.to_json(), backend, schedule,
                   json.dumps(None if target is None else target.to_dict(), sort_keys=True),
                   json.dumps(compiler.identity, sort_keys=True), _resource_key())
            values = active.values
            if key in values:
                return clone(values[key])
            replay = active.replay
            if replay is not None and replay.valid(compiler) and key in replay.values:
                return clone(replay.values[key])
            result = function(compiler, kernel, backend, schedule, target)
            # Callers may mutate metadata or relocate private instruction lists.
            saved = clone(result)
            if active.max_entries is not None and len(values) >= active.max_entries:
                values.pop(next(iter(values)))
            values[key] = saved
            if replay is not None:
                replay.remember(key, saved)
            return result
        return call
    return decorate


def clone_program(program):
    """Copy mutable lowered instructions while retaining immutable graph identity."""
    from .lowering import Instruction, Value

    memo = {}
    atoms = (str, int, float, bool, bytes, type(None), Value)

    def attributes(value):
        if type(value) in atoms:
            return value
        key = id(value)
        if key in memo:
            return memo[key]
        if type(value) is dict:
            result = {}
            memo[key] = result
            result.update((attributes(k), attributes(v)) for k, v in value.items())
            return result
        if type(value) is list:
            result = []
            memo[key] = result
            result.extend(attributes(v) for v in value)
            return result
        if type(value) is tuple:
            items = [attributes(v) for v in value]
            # A tuple may be reached again through a mutable child during copying.
            if key in memo:
                return memo[key]
            result = value if all(a is b for a, b in zip(items, value)) else tuple(items)
            memo[key] = result
            return result
        return deepcopy(value, memo)

    def block(instructions):
        copied = []
        for ins in instructions:
            copied.append(Instruction(ins.op, ins.result, ins.args,
                                      attributes(ins.attrs), block(ins.body) if ins.body else [],
                                      operand_preparation=ins.operand_preparation))
        return copied
    return replace(program, setup=block(program.setup), body=block(program.body),
        workspace_plan=deepcopy(program.workspace_plan), region_plan=deepcopy(program.region_plan),
        block_plan=deepcopy(program.block_plan))


@reuse_emission('arm-program', clone=clone_program)
def arm_program(compiler, kernel, backend, schedule, target):
    """Share lowering between source emission and preparation preflight in one scope."""
    from .arm_pipeline import planned_arm_program
    return planned_arm_program(kernel, backend, schedule, target)


def arm_emitter(backend, engine):
    from .arm_codegen import ArmCEmitter, ArmLLVMEmitter, VectorCEmitter, VectorLLVMEmitter
    if backend not in ('c', 'llvm') or engine not in ('sme', 'sve'):
        raise ValueError('Arm emission requires C/LLVM and SME/SVE')
    if engine == 'sme':
        return ArmCEmitter() if backend == 'c' else ArmLLVMEmitter()
    return VectorCEmitter() if backend == 'c' else VectorLLVMEmitter()


def _resource_key():
    from .resources import current_resources
    return current_resources()


def _frontier_key(compiler, kernel, backend, schedule, target):
    return (kernel.to_json(), backend, schedule,
            json.dumps(None if target is None else target.to_dict(), sort_keys=True),
            json.dumps(compiler.identity, sort_keys=True), _resource_key())


def _frontier_scope(compiler, backend, schedule):
    state = active_scope(compiler)
    return (state if state is not None and state.lowering and state.preparation
            and backend == 'llvm' and schedule.matrix_engine == 'sme' else None)


def remember_emission_program(compiler, kernel, backend, schedule, target, program):
    """Transfer an emitter-owned IR to the next cost inspection, never replay it."""
    state = _frontier_scope(compiler, backend, schedule)
    if state is None:
        return
    if state.frontiers is None:
        state.frontiers = _EmissionReplay(compiler, max_entries=8, max_bytes=32 << 20)
    cache = state.frontiers
    if not cache.valid(compiler):
        return
    # Source metadata exposes these plans; the instruction lists never escape
    # the emitter. Detach plans before transferring the remaining owned IR.
    owned = replace(program, workspace_plan=deepcopy(program.workspace_plan),
                    region_plan=deepcopy(program.region_plan), block_plan=deepcopy(program.block_plan))
    cache.remember(_frontier_key(compiler,kernel,backend,schedule,target), owned)


def arm_emission_program(compiler, kernel, backend, schedule, target):
    """Consume a previously emitted frontier or prepare a fresh lowered copy."""
    state = _frontier_scope(compiler, backend, schedule)
    cache = None if state is None else state.frontiers
    if cache is not None and cache.valid(compiler):
        program = cache.values.pop(_frontier_key(compiler,kernel,backend,schedule,target), None)
        if program is not None:
            # The cumulative byte charge remains conservative for the scope.
            return program
    program = arm_program(compiler,kernel,backend,schedule,target)
    return arm_emitter(backend,schedule.matrix_engine).prepare_program(program)
