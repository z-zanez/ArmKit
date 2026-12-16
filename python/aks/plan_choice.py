"""Internal stride-guarded execution choices without performance sampling.

Selection happens after ordinary buffer validation, never during replay. The
serialized selector is independent of numerical libraries; a complete choice
bundle must additionally authenticate every branch and its execution contract.
"""

from dataclasses import dataclass
from contextlib import nullcontext
import hashlib
import json


def _integer(value, lower, upper, name):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError('invalid ' + name)
    return value


def _plan_contract(kernel, schedule):
    geometry = {'threads', 'task_rows', 'task_policy', 'task_axis', 'task_shape',
                '_compact_bf16_rhs', '_stream_prefix'}
    return kernel.digest, {k: v for k, v in schedule.to_dict().items() if k not in geometry}


@dataclass(frozen=True)
class StrideChoice:
    """Ordered conjunctions over flattened input element strides.

    A branch contains (stride slot, expected stride) pairs. The branch after
    all guarded branches is the unconditional fallback. Tensor values, pointer
    addresses and output contents never participate in selection.
    """

    input_ranks: tuple
    guards: tuple
    output_ranks: tuple = ()

    def __post_init__(self):
        if type(self.input_ranks) not in (tuple, list) or not 1 <= len(self.input_ranks) <= 64:
            raise ValueError('choice requires one through 64 input ranks')
        ranks = tuple(_integer(v, 0, 64, 'input rank') for v in self.input_ranks)
        if type(self.output_ranks) not in (tuple, list) or len(self.output_ranks) > 64:
            raise ValueError('invalid output ranks')
        output_ranks = tuple(_integer(v, 0, 64, 'output rank') for v in self.output_ranks)
        count = sum(ranks) + sum(output_ranks)
        if count > 4096:
            raise ValueError('too many input strides')
        if type(self.guards) not in (tuple, list) or not 1 <= len(self.guards) <= 15:
            raise ValueError('choice requires one through 15 guarded branches')
        guards = []
        for branch in self.guards:
            if type(branch) not in (tuple, list) or not 1 <= len(branch) <= 64:
                raise ValueError('guard must be a nonempty bounded conjunction')
            terms, slots = [], set()
            for term in branch:
                if type(term) not in (tuple, list) or len(term) != 2:
                    raise ValueError('stride term must contain a slot and a value')
                slot = _integer(term[0], 0, count - 1, 'stride slot')
                value = _integer(term[1], -(1 << 63), (1 << 63) - 1, 'element stride')
                if slot in slots:
                    raise ValueError('duplicate stride slot in guard')
                slots.add(slot)
                terms.append((slot, value))
            guards.append(tuple(terms))
        if sum(map(len, guards)) > 64:
            raise ValueError('choice has more than 64 stride terms')
        object.__setattr__(self, 'input_ranks', ranks)
        object.__setattr__(self, 'output_ranks', output_ranks)
        object.__setattr__(self, 'guards', tuple(guards))

    @property
    def stride_count(self): return sum(self.input_ranks) + sum(self.output_ranks)

    @property
    def fallback(self): return len(self.guards)

    def select(self, strides):
        if type(strides) not in (tuple, list) or len(strides) != self.stride_count:
            raise ValueError('input stride count differs')
        strides = tuple(_integer(v, -(1 << 63), (1 << 63) - 1, 'element stride') for v in strides)
        for index, branch in enumerate(self.guards):
            if all(strides[slot] == value for slot, value in branch):
                return index
        return self.fallback

    def to_dict(self):
        result = dict(format='aks-stride-choice', version=1, input_ranks=list(self.input_ranks),
                      guards=[[list(term) for term in branch] for branch in self.guards])
        if self.output_ranks:
            result.update(version=2, output_ranks=list(self.output_ranks))
        return result

    @classmethod
    def from_dict(cls, value):
        keys = {'format', 'version', 'input_ranks', 'guards'}
        if type(value) is dict and value.get('version') == 2:
            keys.add('output_ranks')
        if (type(value) is not dict or set(value) != keys
                or value['format'] != 'aks-stride-choice' or type(value['version']) is not int
                or value['version'] not in (1, 2)
                or (value['version'] == 2 and not value['output_ranks'])):
            raise ValueError('invalid stride choice format')
        return cls(value['input_ranks'], value['guards'], value.get('output_ranks', ()))

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest()

    def emit_c(self, name):
        from .types import valid_name
        if not valid_name(name): raise ValueError('invalid choice symbol')
        terms, ranges = [], []
        for branch in self.guards:
            ranges.append((len(terms), len(branch)))
            terms.extend(branch)

        def literal(value):
            return '(-9223372036854775807LL-1)' if value == -(1 << 63) else str(value) + 'LL'

        return '\n'.join((
            '#include "plan_choice.h"',
            'static const aks_stride_term ' + name + '_terms[] = {' +
                ','.join('{' + str(slot) + ',' + literal(value) + '}' for slot, value in terms) + '};',
            'static const aks_stride_branch ' + name + '_branches[] = {' +
                ','.join('{' + str(first) + ',' + str(count) + '}' for first, count in ranges) + '};',
            'static const aks_stride_choice ' + name + ' = {1,' + str(self.stride_count) + ',' +
                str(len(ranges)) + ',' + str(len(terms)) + ',' + name + '_branches,' + name + '_terms};',
        )) + '\n'


class ChoiceExecutable:
    """Prepare one validated parallel plan, sharing its existing root pool.

    Explicit schedules remain untouched. Root-pool graphs retain the fallback
    geometry instead of flattening smaller-team tasks across the full team.
    """

    def __init__(self, selector, branches):
        from .parallel import ParallelExecutable
        from .runtime import Executable
        from .schedule import Schedule
        from .alias_choice import AliasChoice
        if type(selector) not in (StrideChoice, AliasChoice):
            raise TypeError('choice requires a validated selector')
        branches = tuple(branches)
        if (len(branches) != selector.fallback + 1 or
                type(branches[-1]) not in (Executable, ParallelExecutable) or
                any(type(b) is not type(branches[-1]) for b in branches)):
            raise ValueError('choice requires homogeneous plans and one fallback')
        fallback = branches[-1]
        def schedule(branch):
            return branch.schedule if type(branch) is ParallelExecutable else Schedule(**branch.metadata['metadata']['schedule'])
        self.kernel, self.schedule = fallback.kernel, schedule(fallback)
        if tuple(len(node.shape) for node in self.kernel.inputs) != selector.input_ranks:
            raise ValueError('choice input ranks differ from kernel')
        if type(selector) is AliasChoice:
            selector.validate_kernel(self.kernel)
        elif selector.output_ranks and selector.output_ranks != tuple(len(n.shape) for n in self.kernel.outputs):
            raise ValueError('choice output ranks differ from kernel')
        contract = _plan_contract(self.kernel, self.schedule)

        def root(pool):
            while getattr(pool, '_parent', None) is not None: pool = pool._parent
            return pool

        self.pool = root(fallback.pool) if type(fallback) is ParallelExecutable else None
        for branch in branches:
            if branch.kernel.digest != self.kernel.digest:
                raise ValueError('choice branches compute different kernels')
            if _plan_contract(branch.kernel, schedule(branch)) != contract:
                raise ValueError('choice branches have different numerical or lowering contracts')
            if self.pool is not None and root(branch.pool) is not self.pool:
                raise ValueError('choice branches must share one root pool')
        self.selector, self.branches = selector, branches
        self.workspace_bytes = max(b.workspace_bytes for b in branches)

    @property
    def artifact_children(self): return self.branches

    def _check_target(self, current=None):
        for branch in self.branches:
            branch._check_target(current or (self.pool.target if self.pool is not None else None))

    def _workspace_requirement(self, arrays, outputs):
        # Root-pool graphs can replace the selected plan with its fallback.
        return max(branch._workspace_requirement(arrays, outputs) for branch in self.branches)

    def prepare_launch(self, *, outputs=None, workspace=None, buffer_checks='python', dispatch='ctypes', **inputs):
        from .runtime import Executable
        from .alias_choice import AliasChoice
        with self.pool._borrow() if self.pool is not None else nullcontext():
            if (self.pool is not None and type(self.selector) is StrideChoice
                    and not self.selector.output_ranks and all(branch.pool is self.pool for branch in self.branches)):
                # A same-team graph keeps the selected storage plan. Select
                # before allocating; its ordinary prepare still validates all buffers.
                self._check_target()
                if self.kernel.bind(inputs).digest != self.kernel.digest:
                    raise ValueError('specialization mismatch')
                arrays = [inputs[node.attr('name')] for node in self.kernel.inputs]
                if any(s % a.itemsize for a in arrays for s in a.strides):
                    raise ValueError('strides must be whole elements')
            else:
                # Smaller-team calls can become full-team graph calls, so both
                # plans must fit in the retained allocation.
                arrays, outputs, workspace = Executable._prepare_buffers(self, inputs, outputs, workspace)
            strides = tuple(s // a.itemsize for a in arrays for s in a.strides)
            if type(self.selector) is StrideChoice and self.selector.output_ranks:
                strides += tuple(s // a.itemsize for a in outputs for s in a.strides)
            index = (self.selector.select(strides, inputs=arrays, outputs=outputs)
                     if type(self.selector) is AliasChoice else self.selector.select(strides))
            selected = self.branches[index]
            if self.pool is None:
                if buffer_checks != 'python' or dispatch != 'ctypes':
                    raise ValueError('serial choices use ordinary prepared calls')
                from .runtime import PreparedCall
                return PreparedCall(selected, arrays, outputs, workspace)
            # Return the existing guarded launch unchanged: no choice overhead
            # inside replay, and metadata mutation still requires re-prepare.
            call = selected.prepare_launch(outputs=outputs, workspace=workspace,
                buffer_checks=buffer_checks, dispatch=dispatch, **inputs)
            if selected.pool is not self.pool and self.branches[-1].pool is self.pool:
                call._choice_fallback = self.branches[-1]
            return call

    def prepare(self, **kwargs): return self.prepare_launch(**kwargs)

    def __call__(self, **kwargs): return self.prepare(**kwargs)()

    def export(self, destination):
        from .plan_choice_bundle import export_choice
        return export_choice(self, destination)


def graph_calls(pool, calls):
    """Keep root-pool graph geometry; never widen a worker-view task plan."""
    from .parallel import PreparedLaunch
    converted = {}
    result = []
    for call in calls:
        fallback = call._choice_fallback if type(call) is PreparedLaunch else None
        if fallback is not None and fallback.pool is pool and call._batch.pool is not pool:
            with call._batch.pool._borrow(), call._guard._claim():
                call._guard._validate(pool.target)
                if id(call) not in converted:
                    inputs = dict(zip((n.attr('name') for n in fallback.kernel.inputs), call.inputs))
                    replacement = fallback.prepare_launch(**inputs, outputs=call.outputs,
                        workspace=call.workspace, buffer_checks=call.buffer_checks, dispatch=call.dispatch)
                    # The original standalone call and its graph form share
                    # buffers, so they must also share the in-use guard.
                    replacement._guard._lock = call._guard._lock
                    converted[id(call)] = replacement
            call = converted[id(call)]
        result.append(call)
    return tuple(result)
