"""Shared scratch ownership for sequential tuning and explicit restoration."""
import numpy as np


def workspace_policy(workspace, inputs, outputs, limit, *, compiler=None, entry=None):
    if workspace is None:
        from .runtime import Compiler
        from .tuning_equivalence import supports_entry
        if type(compiler) is Compiler and supports_entry(entry):
            return dict(mode='tuner-shared')
        return None
    if type(workspace) is not np.ndarray:
        raise TypeError('tuning workspace must be a plain NumPy array')
    if (workspace.dtype.hasobject or not workspace.flags.c_contiguous
            or not workspace.flags.writeable or workspace.ctypes.data % 4):
        raise ValueError('tuning workspace must be object-free, writable, contiguous and float-aligned')
    if workspace.nbytes > limit:
        raise ValueError('caller workspace capacity exceeds workspace_limit')
    if any(np.shares_memory(workspace, other) for other in (*inputs.values(), *outputs)):
        raise ValueError('tuning workspace cannot alias tensor buffers')
    return dict(mode='caller-shared', capacity_bytes=workspace.nbytes)


def workspace_request(policy):
    # Capacity is a result of bounded planning, not a caller-owned reservation.
    if policy is not None and policy['mode'] == 'tuner-shared':
        return dict(mode='tuner-shared')
    return policy


def workspace_available(policy, limit, retained):
    if policy is None:
        return limit - retained
    return limit if policy['mode'] == 'tuner-shared' else policy['capacity_bytes']


def plan_workspace(order, allowed, *, inspect, eligible, expired, limit, policy):
    """Inspect bounded candidates without allocating per-candidate scratch."""
    from .tuning_resources import PreflightPolicy
    policy = policy or PreflightPolicy()
    estimates, capacity = {}, 0
    for index in order:
        if index not in allowed or not eligible(index):
            continue
        if expired():
            break
        try:
            estimate = inspect(index)
        except NotImplementedError as error:
            estimates[index] = error
            continue
        estimates[index] = estimate
        if policy.rejection(estimate, limit) is None:
            capacity = max(capacity, estimate.workspace_bytes)
    return capacity, estimates


def validate_workspace_report(report):
    if 'workspace_policy' not in report:
        return
    policy = report['workspace_policy']
    if (not isinstance(policy, dict) or set(policy) != {'mode', 'capacity_bytes'}
            or policy['mode'] not in ('caller-shared', 'tuner-shared') or type(policy['capacity_bytes']) is not int
            or not 0 <= policy['capacity_bytes'] <= report['workspace_limit']):
        raise ValueError('invalid shared workspace policy')
    capacity = policy['capacity_bytes']
    measured = [r for r in report['candidates'] if r['status'] == 'measured']
    if (not measured or report['retained_workspace_bytes'] != capacity
            or any(type(r.get('workspace_bytes')) is not int or not 0 <= r['workspace_bytes'] <= capacity
                   for r in measured)):
        raise ValueError('shared workspace accounting mismatch')
    for row in report['candidates']:
        if row['status'] == 'workspace-skipped':
            required = row.get('preflight', {}).get('workspace_bytes', row.get('workspace_bytes'))
            available = workspace_available(policy, report['workspace_limit'], capacity)
            if type(required) is not int or required <= available:
                raise ValueError('shared workspace rejection mismatch')
