"""Single-kernel adapter for the shared writable-buffer tuning protocol."""
from collections.abc import Mapping

from .access import input_accesses
from .group import KernelGroup
from .group_tuning_state import GroupTuningState, binding_layout
from .graph import _overlap
from .ir import Kernel
from .tuning import _input_keys, _json
from .tuning_batch import NativeBatchPolicy


def execution_counts(repetitions, batch_policy=None):
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError('repetitions must be a positive integer')
    counts = {1, repetitions}
    if batch_policy is not None:
        if not isinstance(batch_policy, NativeBatchPolicy):
            raise TypeError('expected NativeBatchPolicy')
        if repetitions > batch_policy.max_repetitions:
            raise ValueError('initial repetitions exceed native batch limit')
        while repetitions < batch_policy.max_repetitions:
            repetitions = min(repetitions * 2, batch_policy.max_repetitions)
            counts.add(repetitions)
    return tuple(sorted(counts))


def mutable_state(kernel, inputs, outputs, reference, *, repetitions,
                  input_reference=None, snapshot_limit=1 << 30, batch_policy=None, key_inputs=()):
    if not any(r.write for r in input_accesses(kernel)):
        if input_reference is not None:
            raise ValueError('input_reference requires modified inputs')
        return None
    counts = execution_counts(repetitions, batch_policy)
    if not isinstance(reference, Mapping) or not isinstance(input_reference, Mapping):
        raise ValueError('mutable tuning requires reference and input_reference by execution count')
    state = GroupTuningState(KernelGroup('single_tuning_state', (kernel,)), (inputs,),
        None if outputs is None else (outputs,), {n: (rows,) for n, rows in reference.items()},
        repetitions=repetitions, input_reference={n: (row,) for n, row in input_reference.items()},
        snapshot_limit=snapshot_limit, validation_counts=counts)
    _input_keys(state.inputs[0], key_inputs)
    if any(name in state.inputs[0] and _overlap(state.inputs[0][name], out)
           for name in key_inputs for out in state.writable_arrays):
        raise ValueError('key inputs cannot be modified through writable aliases')
    return state


def buffers(state):
    return state.group.kernels[0], state.inputs[0], state.outputs[0], state.references[1]


def references(state):
    return tuple(a for rows in (*state.references.values(), *state.input_references.values()) for a in rows)


def extend_context(context, state):
    if state is not None:
        context.update(bindings=binding_layout((*state.flat_inputs, *state.flat_outputs)),
                       dependency_plan=state.plan.to_dict())
    return context


def reference_options(state):
    names = state.modified_names[0]
    return dict(reference=dict(state.references),
                input_reference={n: dict(zip(names, values)) for n, values in state.input_references.items()},
                snapshot_limit=state.report['snapshot_limit'])


def validate_state_report(report):
    """Reconstruct reference access and snapshot bounds without reading storage."""
    try:
        kernel = Kernel.from_json(_json(report['context']['kernel']))
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError) as error:
        raise ValueError('tuning context mismatch; invalid kernel description') from error
    mutable = any(r.write for r in input_accesses(kernel))
    if not mutable:
        if 'state_policy' in report:
            raise ValueError('state policy requires modified inputs')
        return
    try:
        from .group_policy import _binding_contract
        context = dict(report['context'])
        context['inputs'] = {'0:' + name: value for name, value in context['inputs'].items()}
        context['key_inputs'] = [context.get('key_inputs', {})]
        aliases, poison, low, high, modified = _binding_contract(KernelGroup('single_tuning_state', (kernel,)), context)
        policy = report['state_policy']
        counts = execution_counts(report['repetitions'],
            NativeBatchPolicy(**report['batch_policy']) if 'batch_policy' in report else None)
        expected = dict(protocol='reset-writable-views-before-batch-v2', references=list(counts),
            input_output_aliases=aliases, snapshot_bytes=policy['snapshot_bytes'],
            snapshot_limit=policy['snapshot_limit'], reset_timed=False,
            repetitions_are_consecutive=True, poison_output_indices=poison, modified_inputs=modified)
        if (type(policy['snapshot_bytes']) is not int or type(policy['snapshot_limit']) is not int
                or not 0 <= low <= policy['snapshot_bytes'] <= high
                or policy['snapshot_bytes'] > policy['snapshot_limit']
                or _json(policy) != _json(expected)):
            raise ValueError('invalid mutable tuning state/reset contract')
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise ValueError('invalid mutable tuning state/reset contract') from error
