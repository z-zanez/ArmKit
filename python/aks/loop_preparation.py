"""Loop-invariant packing with explicit per-submission storage and lifetimes."""

from dataclasses import dataclass, replace
import json

import numpy as np

from .arm import lower_sme, lower_sve
from .ir import Kernel
from .loop import Loop, LoopBinding, LoopCall, PreparedLoop, PreparedRegions, TooHardError, _swept
from .preparation import SharedPreparationPlan, validate_preparations
from .preparation_lifetime import _PreparationCall, _PreparationUse, _plan_preparation_lifetimes
from .preparation_lowering import PreparationStage, _select
from .runtime import PreparedCall
from .schedule import Schedule
from .shared_launch import _StageBinary, stage_sources


def _overlaps(a, b):
    try:
        return np.shares_memory(a, b, max_work=10000)
    except TooHardError:
        return True


def _walk(body, path=(), ancestors=(), active=None):
    active = {} if active is None else active
    for index, node in enumerate(body):
        address = (*path, index)
        if type(node) is Loop:
            end = node.start + node.step*max(0, node.count-1)
            yield from _walk(node.body, address, (*ancestors, (address, node)),
                {**active, node.axis: (min(node.start, end), max(node.start, end))})
        else:
            yield address, node, ancestors, active


def _producer_binding(binding, ancestors, depth, *, used):
    if binding is None: return None
    removed = {node.axis for _, node in ancestors[depth:]}
    # Unused ABI operands keep their guards but need no moving address.
    deltas = tuple(d if used and i not in removed else 0 for i, d in enumerate(binding.deltas))
    return LoopBinding(binding.parent, deltas)


def _loop_writes(walked):
    """Swept writes for each loop, including managed calls and private scratch."""
    scopes = {}
    for _, node, ancestors, active in walked:
        call = node.call
        preparation = type(call) is PreparedCall and hasattr(call.executable, '_preparation_inputs')
        writes = [] if preparation else [_swept(array, binding, active) for array, binding in
            zip(call.outputs, node.outputs or (None,)*len(call.outputs))]
        if call.workspace.size: writes.append(call.workspace)
        for path, _ in ancestors:
            scopes.setdefault(path, []).extend(writes)
    return scopes


@dataclass(frozen=True)
class _Entry:
    path: tuple
    node: LoopCall
    ancestors: tuple
    program: object
    backend: str
    destinations: tuple
    input_indices: tuple
    offset: int


@dataclass(frozen=True)
class LoopPreparationPlan:
    _loop: object
    _compiler: object
    _entries: tuple
    workspace_bytes: int
    hoisted_regions: int
    saved_preparation_executions: int
    write_scope: str

    def to_dict(self):
        return dict(kind='loop-invariant-preparation', lifetime='one-submission',
            write_scope=self.write_scope,
            workspace_bytes=self.workspace_bytes, hoisted_regions=self.hoisted_regions,
            saved_preparation_executions=self.saved_preparation_executions,
            source_call_count=self._loop.call_count,
            entries=[dict(path=e.path, kernel=e.program.kernel.digest, backend=e.backend,
                workspace_offset=e.offset, workspace_bytes=e.program.workspace_bytes,
                destinations=e.destinations, input_indices=e.input_indices) for e in self._entries])

    def prepare(self, *, workspace=None, workspace_limit=None, buffer_checks='python', dispatch='ctypes'):
        """Compile stages and retain private storage; no input contents are cached."""
        if workspace_limit is not None and (type(workspace_limit) is not int or workspace_limit < 0):
            raise ValueError('preparation workspace_limit must be a nonnegative integer')
        if workspace_limit is not None and self.workspace_bytes > workspace_limit:
            raise ValueError('preparation workspace exceeds workspace_limit')
        original, pool = self._loop, self._loop.pool
        with pool._borrow(), original._claim_all():
            original._validate_metadata()
            if workspace is None: workspace = np.empty((self.workspace_bytes+7)//8, 'u8').view('u1')
            if (type(workspace) is not np.ndarray or workspace.dtype != np.dtype('u1') or
                    not workspace.flags.c_contiguous or not workspace.flags.writeable or
                    workspace.ctypes.data % 8 or workspace.nbytes < self.workspace_bytes):
                raise ValueError('preparation workspace requires aligned writable contiguous uint8 storage')
            if any(_overlaps(workspace, a) for a in (*original._region_reads, *original._region_writes)):
                raise ValueError('preparation workspace overlaps loop tensors or scratch')
            storage = workspace.reshape(-1)
            replacements, prefixes = {}, {}
            for entry in self._entries:
                program, template = entry.program, entry.node
                # Loop placement does not change the stage binary or packed layout.
                identity = SharedPreparationPlan(json.dumps(dict(kind='loop-local-preparation',
                    kernel=program.kernel.digest, schedule=program.schedule.to_dict(),
                    workspace_bytes=program.workspace_bytes, target=pool.target.to_dict()), sort_keys=True))
                specs, retained = [], set()
                for i, region in enumerate(program.preparations):
                    if entry.destinations[i] is None:
                        retained.update(range(region.start, region.stop))
                    else:
                        specs.append(PreparationStage('prepare', 0, i,
                            _select(program, [], program.setup[region.start:region.stop])))
                # Changing operands stay in the consumer, avoiding extra calls
                # and streaming-mode transitions on every loop iteration.
                setup = [ins for i, ins in enumerate(program.setup) if i in retained]
                specs.append(PreparationStage('compute', 0, None, _select(program, setup, program.body)))
                scratch = storage[entry.offset:entry.offset+program.workspace_bytes]
                local = []
                for spec, (source, _, metadata) in zip(specs,
                        stage_sources(self._compiler, specs, identity, entry.backend)):
                    producer = spec.role == 'prepare'
                    if producer: metadata['preparation_inputs'] = list(entry.input_indices[spec.region])
                    library, saved = self._compiler._build_artifact(source, entry.backend, metadata)
                    binary = _StageBinary(spec, library, saved)
                    binary._check_target(pool.target)
                    call = PreparedCall(binary, template.call.inputs, template.call.outputs, scratch)
                    if producer:
                        depth = entry.destinations[spec.region]
                        inputs = tuple(_producer_binding(binding, entry.ancestors, depth,
                            used=i in entry.input_indices[spec.region]) for i, binding in enumerate(
                                template.inputs or (None,)*len(call.inputs)))
                        outputs = tuple(_producer_binding(binding, entry.ancestors, depth, used=False)
                                        for binding in (template.outputs or (None,)*len(call.outputs)))
                        node = LoopCall(call, inputs, outputs)
                        prefixes.setdefault(entry.ancestors[depth][0], []).append(node)
                        continue
                    else:
                        node = LoopCall(call, template.inputs, template.outputs)
                    local.append(node)
                replacements[entry.path] = tuple(local)

            def rewrite(body, path=()):
                result = []
                for index, node in enumerate(body):
                    address = (*path, index)
                    result.extend(prefixes.get(address, ()))
                    if type(node) is Loop: result.append(replace(node, body=rewrite(node.body, address)))
                    else: result.extend(replacements.get(address, (node,)))
                return tuple(result)
            body = rewrite(original._body)
        result = pool.prepare_loop(body, buffer_checks=buffer_checks, dispatch=dispatch)
        result._claim_locks = tuple({id(lock): lock for lock in (*result._claim_locks, *original._claim_locks)}.values())
        result._retain_buffer_metadata((*original._buffers, workspace))
        result._outputs = original._outputs
        result.preparation_plan = self.to_dict()
        result.preparation_workspace = workspace
        result._original_preparation_loop = original
        return result


@dataclass(frozen=True)
class RegionPreparationPlan:
    _regions: object
    _plans: tuple

    @property
    def workspace_bytes(self): return sum(p.workspace_bytes for p in self._plans)

    @property
    def hoisted_regions(self): return sum(p.hoisted_regions for p in self._plans)

    @property
    def saved_preparation_executions(self): return sum(p.saved_preparation_executions for p in self._plans)

    def to_dict(self):
        return dict(kind='independent-region-preparation', lifetime='one-submission',
            workspace_bytes=self.workspace_bytes, hoisted_regions=self.hoisted_regions,
            saved_preparation_executions=self.saved_preparation_executions,
            regions=[p.to_dict() for p in self._plans])

    def prepare(self, *, workspace=None, workspace_limit=None, buffer_checks='python', dispatch='ctypes'):
        if workspace_limit is not None and (type(workspace_limit) is not int or workspace_limit < 0):
            raise ValueError('preparation workspace_limit must be a nonnegative integer')
        if workspace_limit is not None and self.workspace_bytes > workspace_limit:
            raise ValueError('preparation workspace exceeds workspace_limit')
        if workspace is None: workspace = np.empty((self.workspace_bytes+7)//8, 'u8').view('u1')
        if (type(workspace) is not np.ndarray or workspace.dtype != np.dtype('u1') or
                not workspace.flags.c_contiguous or not workspace.flags.writeable or
                workspace.ctypes.data % 8 or workspace.nbytes < self.workspace_bytes):
            raise ValueError('preparation workspace requires aligned writable contiguous uint8 storage')
        original, loops, offset = self._regions, [], 0
        storage = workspace.reshape(-1)
        with original.pool._borrow(), original._claim_all(): original._validate_metadata()
        for plan in self._plans:
            loops.append(plan.prepare(workspace=storage[offset:offset+plan.workspace_bytes], buffer_checks=buffer_checks))
            offset += plan.workspace_bytes
        result = original.pool.prepare_regions(loops, buffer_checks=buffer_checks, dispatch=dispatch)
        result._claim_locks = tuple({id(lock): lock for lock in (*result._claim_locks, *original._claim_locks)}.values())
        result._retain_buffer_metadata((*original._buffers, workspace))
        result._outputs = original._outputs
        result.preparation_plan, result.preparation_workspace = self.to_dict(), workspace
        result._original_preparation_regions = original
        return result


def inspect_loop_preparations(loop, *, compiler=None, write_scope='submission'):
    if write_scope not in ('loop', 'submission'):
        raise ValueError('preparation write_scope must be loop or submission')
    if type(loop) is PreparedRegions:
        with loop.pool._borrow(), loop._claim_all(): loop._validate_metadata()
        return RegionPreparationPlan(loop, tuple(inspect_loop_preparations(member,
            compiler=compiler, write_scope=write_scope) for member in loop.loops))
    if type(loop) is not PreparedLoop: raise TypeError('preparation hoisting requires a PreparedLoop')
    compiler = compiler or loop.pool.compiler
    if compiler is None: raise ValueError('preparation hoisting requires a compiler, not an AOT-only pool')
    templates, facts, programs = {}, [], {}
    with loop.pool._borrow(), loop._claim_all():
        loop._validate_metadata()
        walked = tuple(_walk(loop._body))
        writes = _loop_writes(walked) if write_scope == 'loop' else None
        for path, node, ancestors, active in walked:
            if type(node.call) is not PreparedCall or not ancestors or any(not n.count for _, n in ancestors): continue
            executable = node.call.executable
            metadata = executable.metadata.get('metadata', {})
            if 'preparation_stage' in metadata: continue
            options = metadata.get('schedule', {})
            if options.get('matrix_engine') not in ('sme', 'sve') or options.get('threads', 1) != 1: continue
            if id(executable) not in programs:
                schedule, backend = Schedule(**options), metadata['backend']
                _, _, current = compiler._source(executable.kernel, backend, schedule, loop.pool.target)
                if current['source_sha256'] != metadata.get('source_sha256'):
                    raise ValueError('loop kernel source differs from the current compiler')
                program = (lower_sme if schedule.matrix_engine == 'sme' else lower_sve)(
                    executable.kernel, schedule, loop.pool.target)
                if tuple(n.attr('name') for n in program.kernel.inputs) != tuple(n.attr('name') for n in executable.kernel.inputs):
                    raise ValueError('lowering changed loop input ABI order')
                if program.preparations: validate_preparations(program)
                programs[id(executable)] = program, backend
            program, backend = programs[id(executable)]
            regions, input_indices = [], []
            bindings = node.inputs or (None,)*len(node.call.inputs)
            for region in program.preparations:
                used = tuple(i for i, tensor in enumerate(program.kernel.inputs)
                             if tensor in Kernel('operand', region.operand).inputs)
                input_indices.append(used)
                sources = tuple(_swept(node.call.inputs[i], bindings[i], active) for i in used) if region.size else ()
                moving, written = [], []
                for scope, ancestor in ancestors:
                    moving.append(any(bindings[i] is not None and bindings[i].deltas[ancestor.axis] for i in used))
                    # Writes outside the crossed loop remain on the same side
                    # of the producer boundary. Ambiguous aliases block reuse.
                    effects = writes.get(scope, ()) if writes is not None else loop._region_writes
                    written.append(any(_overlaps(source, write) for source in sources for write in effects))
                regions.append(_PreparationUse(region.size, tuple(moving), tuple(written)))
            facts.append(_PreparationCall(path, tuple(n.count for _, n in ancestors),
                                          program.workspace_bytes, tuple(regions)))
            templates[path] = node, ancestors, program, backend, tuple(input_indices)
    layout = _plan_preparation_lifetimes(facts)
    entries = []
    for placement in layout.entries:
        node, ancestors, program, backend, indices = templates[placement.path]
        entries.append(_Entry(placement.path, node, ancestors, program, backend,
                              placement.destinations, indices, placement.offset))
    return LoopPreparationPlan(loop, compiler, tuple(entries), layout.workspace_bytes,
                               layout.hoisted_regions, layout.saved_preparation_executions, write_scope)
