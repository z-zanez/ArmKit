"""Hard-bounded tuning in an exec-created worker with private tensor snapshots."""
from contextlib import nullcontext
from dataclasses import asdict
import inspect
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import traceback

from .tuning import TuningConfig, _json, load_tuning_report, tune

_SCOPE = '_aks_isolated_tuning'


def _report_context(report):
    return report['request']['context'] if report.get('format') == 'aks-grid-tuning' else report['context']


def _bundle(kind, directory):
    from .bundle import OperatorBundle
    from .program_bundle import ProgramBundle
    from .function_bundle import FunctionBundle
    constructors = dict(operator=OperatorBundle, program=ProgramBundle, function=FunctionBundle)
    if kind not in constructors: raise ValueError('invalid isolated bundle kind')
    return constructors[kind](directory)


def _write(path, data):
    staged = Path(str(path)+'.tmp')
    staged.write_text(_json(data)+'\n', encoding='utf-8')
    os.replace(staged, path)


def _supervise(command, seconds, log, *, progress=None):
    """Kill the owned process group before reaping the still-owned leader."""
    begin = time.monotonic()
    with Path(log).open('xb') as stream:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
            stderr=subprocess.STDOUT, start_new_session=True)
        try:
            previous, phase_start = None, begin
            while True:
                remaining = seconds-(time.monotonic()-begin)
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, seconds)
                try:
                    code = process.wait(timeout=min(.05, remaining))
                    break
                except subprocess.TimeoutExpired:
                    if progress is None or not Path(progress).is_file():
                        continue
                    event = json.loads(Path(progress).read_text())
                    if event != previous:
                        previous, phase_start = event, time.monotonic()
                    limit = event.get('phase_seconds')
                    if (type(event.get('candidate')) is int and type(limit) in (int, float)
                            and math.isfinite(limit) and limit > 0
                            and time.monotonic()-phase_start >= limit):
                        from .isolated_recovery import CandidateTimeout
                        raise CandidateTimeout(command, limit, event)
        except BaseException:
            if process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait()
            raise
    return code, time.monotonic()-begin


class IsolatedTuningError(RuntimeError):
    def __init__(self, message, report):
        super().__init__(message)
        self._report = _json(report)

    @property
    def report(self): return json.loads(self._report)


class IsolatedTuningTimeout(IsolatedTuningError, TimeoutError):
    pass


class IsolatedTuningResult:
    """Verified measurement and existing AOT bundle, not a caller-bound call."""
    def __init__(self, directory):
        self.directory = Path(directory)
        if self.directory.is_symlink(): raise ValueError('isolated result root cannot be a symlink')
        self._report = _json(load_tuning_report(self.directory/'tuning.json'))
        self._execution = _json(json.loads((self.directory/'execution.json').read_text()))
        if self.execution['status'] != 'passed':
            raise ValueError('isolated tuning did not complete')
        report = self.report
        scope = _report_context(report)['environment'].get(_SCOPE, {})
        if (scope.get('request_sha256') != self.execution['request_sha256']
                or scope.get('memory') != 'private-copy-worker-first-touch'
                or scope.get('caller_numa_placement_preserved') is not False):
            raise ValueError('isolated result context mismatch')
        if ('recovery' in self.execution and (scope.get('recovery') != self.execution['recovery']
                or scope.get('original_indices') != self.execution.get('original_indices'))):
            raise ValueError('isolated recovery context mismatch')
        if _result_files(self.directory) != self.execution['files']:
            raise ValueError('isolated result file checksum mismatch')
        configuration_type = TuningConfig
        if report.get('format') == 'aks-group-tuning':
            from .group_schedule import GroupScheduleConfig
            configuration_type = GroupScheduleConfig
        self.configuration = configuration_type.from_dict(report['candidates'][report['selected']]['configuration'])
        kind = self.execution['bundle_kind']
        self.bundle = _bundle(kind, self.directory/'bundle')

    @property
    def report(self): return json.loads(self._report)

    @property
    def execution(self): return json.loads(self._execution)


def _result_files(directory):
    from .runtime import file_hash
    root = Path(directory)
    files = [root/'tuning.json', *(p for p in (root/'bundle').rglob('*') if p.is_file())]
    if any(p.is_symlink() for p in files): raise ValueError('linked isolated result file')
    return {p.relative_to(root).as_posix():file_hash(p) for p in files}


def _candidate_cpus(configurations, cpus, affinity):
    from .pool import validate_cpus
    if cpus is not None:
        cpus = tuple(cpus)
    if configurations is None:
        return validate_cpus(1 if cpus is None else len(cpus), cpus, affinity), True
    workers = max(c.schedule.threads for c in configurations)
    needs_pool = workers > 1 or any(c.partition is not None for c in configurations)
    return validate_cpus(workers, cpus, affinity), needs_pool


def tune_isolated(kernel, inputs, configurations=None, *, directory, compiler, reference,
                  rtol, atol, environment, outputs=None, workspace=None, input_reference=None,
                  cpus=None, target=None, max_seconds=300, tuning=None):
    """Run the existing tuner under a hard worker deadline, without caller writes.

    Tensor snapshots preserve aliases, views and alignment modulo 64, not the
    caller's NUMA/HBM placement. Results describe worker-private first-touch
    storage. Compilation, preparation, checks, measurement and export all run
    in the worker. Staging precedes the deadline and obeys snapshot_limit.
    A stuck candidate can be excluded by a fresh worker within the same total
    deadline. Incorrect results and a stuck confirmation reference still abort.
    Omitted configurations use ordinary automatic discovery inside the worker.
    Explicit cpus bounds automatic discovery; omission uses one CPU. Mixed
    explicit thread budgets share one pool sized for the largest candidate.
    """
    from .group import KernelGroup
    if isinstance(kernel, KernelGroup):
        from .isolated_group import tune_group_isolated
        return tune_group_isolated(kernel, inputs, configurations, directory=directory,
            compiler=compiler, reference=reference, rtol=rtol, atol=atol, environment=environment,
            outputs=outputs, workspace=workspace, input_reference=input_reference,
            cpus=cpus, target=target, max_seconds=max_seconds, tuning=tuning)
    from .runtime import Compiler, Toolchain
    from .target import Target
    from .tuning_transport import snapshot
    from .tuning_selection import ConfirmationPolicy
    from .tuning_resources import PreflightPolicy
    from .tuning_batch import NativeBatchPolicy
    if sys.platform != 'linux':
        raise NotImplementedError('isolated tuning requires Linux process-group supervision')
    if type(compiler) is not Compiler or type(compiler.toolchain) is not Toolchain:
        raise TypeError('isolated tuning requires the built-in Compiler and Toolchain')
    if type(max_seconds) not in (int, float) or not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError('max_seconds must be finite and positive')
    if not isinstance(environment, dict) or not environment or _SCOPE in environment:
        raise ValueError('record a nonempty environment without reserved isolated context')
    options = dict(tuning or {})
    excluded = {'kernel','inputs','configurations','compiler','reference','rtol','atol','environment',
                'outputs','workspace','input_reference','pool','target','max_seconds','_entry'}
    allowed = set(inspect.signature(tune).parameters)-excluded
    if configurations is None:
        from .auto_schedule import tune_auto
        allowed |= set(inspect.signature(tune_auto).parameters)-excluded-{'database','options'}
        allowed.discard('proposer')
    if set(options) - allowed:
        raise ValueError('unknown or isolated-owned tuning option')
    for name, cls in (('policy', ConfirmationPolicy), ('preflight', PreflightPolicy), ('batch_policy', NativeBatchPolicy)):
        if options.get(name) is not None:
            if type(options[name]) is not cls: raise TypeError('invalid isolated '+name)
            options[name] = asdict(options[name])
    configs = None if configurations is None else tuple(configurations)
    if configs is not None and (not configs or any(type(c) is not TuningConfig for c in configs)):
        raise TypeError('isolated tuning requires TuningConfig candidates')
    affinity = sorted(os.sched_getaffinity(0))
    cpus, needs_pool = _candidate_cpus(configs, cpus, affinity)
    target = target or Target.host()
    if target != Target.host(): raise ValueError('isolated tuning requires the observed host target')
    request = dict(version=1, kernel=kernel.to_dict(),
        configurations=None if configs is None else [c.to_dict() for c in configs],
        toolchain=asdict(compiler.toolchain), compiler_identity=compiler.identity,
        target=target.to_dict(), cpus=cpus, affinity=affinity, needs_pool=needs_pool,
        rtol=rtol, atol=atol, environment=environment, max_seconds=max_seconds, tuning=options)
    return _run_request(request, dict(inputs=inputs, outputs=outputs, workspace=workspace,
                        reference=reference, input_reference=input_reference), directory)


def _run_request(request, tensors, directory):
    from .tuning_transport import snapshot
    max_seconds, options = request['max_seconds'], request['tuning']
    path = Path(directory).absolute()
    path.mkdir(parents=True, exist_ok=False)
    execution = dict(version=1, status='staging', deadline_seconds=max_seconds,
        deadline_scope='worker-start-through-artifact-export', caller_buffers_modified=False,
        memory='private-copy-worker-first-touch', caller_numa_placement_preserved=False)
    _write(path/'execution.json', execution)
    with tempfile.TemporaryDirectory(prefix='.worker-', dir=path) as temporary:
        work = Path(temporary)
        data = snapshot(tensors, work/'arrays', options.get('snapshot_limit', 1 << 30))
        request = dict(request, cache=str(work/'cache'), data=data)
        _write(work/'request.json', request)
        from .runtime import file_hash
        execution.update(status='running', request_sha256=file_hash(work/'request.json'),
                         snapshot_bytes=data['bytes'])
        _write(path/'execution.json', execution)
        bootstrap = 'import sys; sys.path.insert(0,sys.argv.pop(1)); from aks.isolated_tuning import _worker; _worker()'
        command = [sys.executable, '-I', '-c', bootstrap, str(Path(__file__).resolve().parent.parent), str(work)]
        from .isolated_recovery import CandidateTimeout, can_continue
        begin, excluded, recovery = time.monotonic(), [], []
        while True:
            remaining = max_seconds-(time.monotonic()-begin)
            _write(work/'attempt.json', dict(excluded=excluded, recovery=recovery, remaining=remaining))
            _write(work/'progress.json', dict(candidate=None, phase='startup'))
            log = path/('worker.log' if not recovery else f'worker-{len(recovery)}.log')
            try:
                if remaining <= 0: raise subprocess.TimeoutExpired(command, max_seconds)
                code, _ = _supervise(command, remaining, log, progress=work/'progress.json')
                break
            except subprocess.TimeoutExpired as error:
                progress = (error.progress if isinstance(error, CandidateTimeout)
                            else json.loads((work/'progress.json').read_text()))
                contract = json.loads((work/'search.json').read_text()) if (work/'search.json').is_file() else None
                if (isinstance(error, CandidateTimeout) and contract is not None
                        and can_continue(contract, excluded, progress)
                        and time.monotonic()-begin < max_seconds):
                    excluded.append(progress['candidate'])
                    recovery.append(dict(candidate=progress['candidate'], phase=progress['phase'],
                        phase_seconds=contract['phase_seconds'], configuration=contract['configurations'][progress['candidate']],
                        elapsed_seconds=time.monotonic()-begin, worker_log=log.name))
                    execution.update(recovery=recovery)
                    _write(path/'execution.json', execution)
                    continue
                execution.update(status='timeout', progress=progress, recovery=recovery)
                _write(path/'execution.json', execution)
                raise IsolatedTuningTimeout('isolated tuning deadline expired; no winner selected', execution) from error
            except BaseException:
                execution.update(status='interrupted')
                _write(path/'execution.json', execution)
                raise
        execution.update(exit_code=code, worker_seconds=time.monotonic()-begin, recovery=recovery)
        result_path = work/'result.json'
        result = json.loads(result_path.read_text()) if result_path.is_file() else {}
        if code or result.get('status') != 'passed':
            execution.update(status='failed', error=result.get('error', 'worker exited without a complete result'))
            _write(path/'execution.json', execution)
            raise IsolatedTuningError('isolated tuning failed; see worker.log', execution)
        report = load_tuning_report(work/'tuning.json')
        if _report_context(report)['environment'][_SCOPE]['request_sha256'] != execution['request_sha256']:
            raise ValueError('isolated tuning result belongs to a different request')
        kind = result['bundle_kind']
        _bundle(kind, work/'bundle')
        os.rename(work/'bundle', path/'bundle')
        os.rename(work/'tuning.json', path/'tuning.json')
        execution.update(status='passed', bundle_kind=kind, bindings=result.get('bindings'),
                         original_indices=result['original_indices'], files=_result_files(path))
        _write(path/'execution.json', execution)
    return IsolatedTuningResult(path)


def _worker():
    from .ir import Kernel
    from .runtime import Compiler, Toolchain, file_hash
    from .target import Target
    from .pool import NativePool
    from .tuning_transport import restore
    from .tuning_progress import observe
    from .tuning_selection import ConfirmationPolicy
    from .tuning_resources import PreflightPolicy
    from .tuning_batch import NativeBatchPolicy
    work = Path(sys.argv[1])
    try:
        request = json.loads((work/'request.json').read_text())
        attempt = json.loads((work/'attempt.json').read_text())
        if request['version'] != 1: raise ValueError('unsupported isolated tuning request')
        if sorted(os.sched_getaffinity(0)) != request['affinity']:
            raise ValueError('isolated worker affinity changed')
        target = Target(**request['target'])
        if Target.host() != target: raise ValueError('isolated worker target changed')
        compiler = Compiler(Toolchain(**request['toolchain']), request['cache'])
        if compiler.identity != request['compiler_identity']:
            raise ValueError('isolated worker toolchain changed')
        options = request['tuning']
        for name, cls in (('policy', ConfirmationPolicy), ('preflight', PreflightPolicy), ('batch_policy', NativeBatchPolicy)):
            if options.get(name) is not None: options[name] = cls(**options[name])
        data = restore(request['data'], work/'arrays', options.get('snapshot_limit', 1 << 30))
        if request.get('kind') == 'grid':
            from .isolated_grid import run_worker
            run_worker(work, request, attempt, compiler, target, data, options)
            return
        if request.get('kind') == 'group':
            from .isolated_group import run_worker
            run_worker(work, request, attempt, compiler, target, data, options)
            return
        kernel = Kernel.from_json(_json(request['kernel']))
        configs = (None if request['configurations'] is None else
                   tuple(TuningConfig.from_dict(c) for c in request['configurations']))
        environment = dict(caller_environment=request['environment'], memory='private-copy-worker-first-touch')
        environment[_SCOPE] = dict(version=1, memory='private-copy-worker-first-touch',
            request_sha256=file_hash(work/'request.json'), caller_numa_placement_preserved=False)
        pool_scope = (NativePool(len(request['cpus']), cpus=request['cpus'], compiler=compiler)
                      if request['needs_pool'] else nullcontext(None))
        with pool_scope as pool:
            inputs = data.pop('inputs')
            from .isolated_recovery import search_contract, surviving_candidates
            if configs is None:
                from .auto_schedule import _discover_auto, _PLAN_KEY
                keys = set(inspect.signature(_discover_auto).parameters)-{'kernel','inputs','compiler','pool','target','outputs'}
                discovery = {k:options[k] for k in keys if k in options}
                for k in keys-{'workspace_limit'}: options.pop(k, None)
                _write(work/'progress.json', dict(candidate=None, phase='discovery'))
                if (work/'search.json').is_file():
                    frozen = json.loads((work/'search.json').read_text())
                    configs = tuple(TuningConfig.from_dict(c) for c in frozen['configurations'])
                    environment[_PLAN_KEY] = frozen['discovery']
                else:
                    kernel, configs, environment[_PLAN_KEY] = _discover_auto(kernel, inputs,
                        compiler=compiler, pool=pool, target=target, outputs=data.get('outputs'), **discovery)
                options.setdefault('policy', ConfirmationPolicy(reference_index=0))
            if (work/'search.json').is_file():
                contract = json.loads((work/'search.json').read_text())
            else:
                contract = search_contract(configs, options, request['max_seconds'])
                if request['configurations'] is None:
                    contract['discovery'] = environment[_PLAN_KEY]
                _write(work/'search.json', contract)
            configs, indices, options = surviving_candidates(contract, attempt['excluded'], options)
            environment[_SCOPE].update(recovery=attempt['recovery'], original_indices=indices)
            sequence = 0
            def progress(event):
                nonlocal sequence
                sequence += 1
                _write(work/'progress.json', dict(event, candidate=indices[event['candidate']],
                    sequence=sequence, phase_seconds=contract['phase_seconds']))
            with observe(progress):
                result = tune(kernel, inputs, configs, compiler=compiler, pool=pool,
                    target=target, rtol=request['rtol'], atol=request['atol'], environment=environment,
                    max_seconds=attempt['remaining'], **data, **options)
            _write(work/'progress.json', dict(candidate=None, phase='export'))
            result.save(work/'tuning.json')
            if result.configuration.partition is None:
                from .bundle import export_bundle
                export_bundle(result.executable, work/'bundle')
                kind, bindings = 'operator', None
            else:
                from .program_bundle import export_program
                # Use the retained prepared-call views, not another snapshot.
                bindings = {n.attr('name'):'input/'+n.attr('name') for n in kernel.inputs}
                public = {bindings[name]: value for name,value in inputs.items()}
                output_names = ['output/'+str(i) for i in range(len(result.call.outputs))]
                public.update(zip(output_names, result.call.outputs))
                export_program(result.call.graph, work/'bundle', bindings=public)
                kind, bindings = 'program', dict(inputs=bindings, outputs=output_names)
        _write(work/'result.json', dict(status='passed', bundle_kind=kind, bindings=bindings, original_indices=indices))
    except BaseException as error:
        _write(work/'result.json', dict(status='failed', error=type(error).__name__+': '+str(error)))
        traceback.print_exc()
        raise SystemExit(1)
