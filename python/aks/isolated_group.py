"""Whole-group searches through the existing snapshot and deadline supervisor."""

from dataclasses import asdict
import inspect
import json
import math
import os
import sys

from .group_schedule import GroupScheduleConfig


def tune_group_isolated(group, inputs, configurations, *, directory, compiler, reference,
                        rtol, atol, environment, outputs, workspace, input_reference,
                        cpus, target, max_seconds, tuning):
    from .group_tuning import _group_request
    from .isolated_tuning import _SCOPE, _run_request
    from .pool import validate_cpus
    from .runtime import Compiler, Toolchain
    from .target import Target
    from .tuning_selection import ConfirmationPolicy

    if sys.platform != 'linux':
        raise NotImplementedError('isolated tuning requires Linux process-group supervision')
    if type(compiler) is not Compiler or type(compiler.toolchain) is not Toolchain:
        raise TypeError('isolated tuning requires the built-in Compiler and Toolchain')
    if type(max_seconds) not in (int, float) or not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError('max_seconds must be finite and positive')
    if not isinstance(environment, dict) or not environment or _SCOPE in environment:
        raise ValueError('record a nonempty environment without reserved isolated context')
    if tuning is not None and type(tuning) is not dict: raise TypeError('tuning must be a dictionary')
    options = dict(tuning or {})
    owned = {'group','inputs','configurations','compiler','pool','reference','rtol','atol',
             'environment','outputs','target','workspace','max_seconds','input_reference'}
    allowed = set(inspect.signature(_group_request).parameters)-owned
    if configurations is None: allowed |= {'backend','policies','member_options'}
    if set(options)-allowed: raise ValueError('unknown or isolated-owned group tuning option')
    if options.get('policy') is not None:
        if type(options['policy']) is not ConfirmationPolicy: raise TypeError('invalid isolated policy')
        options['policy'] = asdict(options['policy'])
    configs = None if configurations is None else tuple(configurations)
    if configs is not None and (not configs or any(type(c) is not GroupScheduleConfig for c in configs)):
        raise TypeError('isolated groups require GroupScheduleConfig candidates')
    affinity = sorted(os.sched_getaffinity(0))
    cpus = None if cpus is None else tuple(cpus)
    workers = (1 if cpus is None else len(cpus)) if configs is None else max(
        (s.threads for c in configs for s in c.schedules), default=1)
    # Even all-serial members may use an explicitly larger shared graph pool.
    if cpus is not None: workers = len(cpus)
    cpus = validate_cpus(workers, cpus, affinity)
    target = target or Target.host()
    if target != Target.host(): raise ValueError('isolated tuning requires the observed host target')
    request = dict(version=1, kind='group', group=group.to_dict(),
        configurations=None if configs is None else [c.to_dict() for c in configs],
        toolchain=asdict(compiler.toolchain), compiler_identity=compiler.identity,
        target=target.to_dict(), cpus=cpus, affinity=affinity, needs_pool=True,
        rtol=rtol, atol=atol, environment=environment, max_seconds=max_seconds, tuning=options)
    return _run_request(request, dict(inputs=inputs, outputs=outputs, workspace=workspace,
        reference=reference, input_reference=input_reference), directory)


def run_worker(work, request, attempt, compiler, target, data, options):
    from . import isolated_tuning as isolated
    from .group import KernelGroup
    from .group_schedule import plan_group_schedules
    from .group_tuning import tune_group
    from .isolated_recovery import search_contract, surviving_candidates
    from .pool import NativePool
    from .program_bundle import export_program
    from .runtime import file_hash
    from .tuning_progress import observe
    from .tuning_selection import ConfirmationPolicy

    inputs = data.pop('inputs')
    group = KernelGroup.from_json(json.dumps(request['group'])).bind(inputs)
    environment = dict(caller_environment=request['environment'], memory='private-copy-worker-first-touch')
    scope = dict(version=1, memory='private-copy-worker-first-touch',
        request_sha256=file_hash(work/'request.json'), caller_numa_placement_preserved=False)
    environment[isolated._SCOPE] = scope
    discovery = {name:options.pop(name) for name in ('backend','policies','member_options') if name in options}
    automatic = request['configurations'] is None
    if automatic: options.setdefault('policy', ConfirmationPolicy(0))
    with NativePool(len(request['cpus']), cpus=request['cpus'], compiler=compiler) as pool:
        if (work/'search.json').is_file():
            contract = json.loads((work/'search.json').read_text())
        else:
            isolated._write(work/'progress.json', dict(candidate=None, phase='discovery'))
            if automatic:
                plan = plan_group_schedules(group, compiler=compiler, target=target,
                    workers=len(pool.cpus), workspace_limit=options.get('workspace_limit',1 << 30),
                    max_candidates=options.get('max_candidates',32), **discovery)
                configs = plan.configurations
                if not configs: raise ValueError('no group configurations fit the discovery budget')
            else:
                configs = tuple(GroupScheduleConfig.from_dict(c) for c in request['configurations'])
            contract = search_contract(configs, options, request['max_seconds'])
            if automatic: contract['discovery'] = plan.report
            isolated._write(work/'search.json', contract)
        if automatic: environment['aks_group_schedule_discovery'] = contract['discovery']
        configs, indices, options = surviving_candidates(contract, attempt['excluded'], options)
        options.pop('search_order', None)
        scope.update(recovery=attempt['recovery'], original_indices=indices)
        sequence = 0
        def progress(event):
            nonlocal sequence
            sequence += 1
            isolated._write(work/'progress.json', dict(event, candidate=indices[event['candidate']],
                sequence=sequence, phase_seconds=contract['phase_seconds']))
        with observe(progress):
            result = tune_group(group, inputs, configs, compiler=compiler, pool=pool,
                target=target, reference=data.pop('reference'), rtol=request['rtol'], atol=request['atol'],
                environment=environment, max_seconds=attempt['remaining'], **data, **options)
        isolated._write(work/'progress.json', dict(candidate=None, phase='export'))
        result.save(work/'tuning.json')
        names = [{name:f'input/{i}/{name}' for name in values} for i,values in enumerate(inputs)]
        public = {names[i][name]:value for i,values in enumerate(inputs) for name,value in values.items()}
        outputs = [[f'output/{i}/{j}' for j in range(len(out))] for i,out in enumerate(result.prepared.outputs)]
        public.update({name:value for names,out in zip(outputs,result.prepared.outputs) for name,value in zip(names,out)})
        export_program(result.prepared, work/'bundle', bindings=public)
    isolated._write(work/'result.json', dict(status='passed', bundle_kind='program',
        bindings=dict(inputs=names,outputs=outputs), original_indices=indices))
