"""Process-scoped Linux perf integration, separate from kernel timing."""

import csv
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import time


DEFAULT_EVENTS = ('cycles:u', 'instructions:u', 'cache-misses:u')


def _events(events):
    if isinstance(events, (str, bytes)):
        raise TypeError('events must be a sequence of event names')
    events = tuple(events)
    if not events or len(events) != len(set(events)):
        raise ValueError('events must be nonempty and unique')
    if any(not isinstance(event, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*(?::[ukhp]+)?', event)
           for event in events):
        raise ValueError('use named perf events or raw rHEX events, with optional privilege modifiers')
    return events


def _number(value):
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError('invalid perf numeric field: ' + value) from None
    if not number.is_finite() or number < 0:
        raise ValueError('perf numeric fields must be finite and nonnegative')
    if number == number.to_integral_value():
        return int(number)
    result = float(number)
    if not math.isfinite(result):
        raise ValueError('perf numeric field is out of range')
    return result


def parse_perf_stat(text, events=DEFAULT_EVENTS):
    """Parse aggregate, non-interval perf stat -x ';' output in the C locale.

    Counts are perf's already-scaled values; never scale them a second time.
    Raw fields retain precision and optional metric columns for inspection.
    Per-CPU, interval, repeated-run and PMU-qualified CSV are not accepted.
    """
    events = _events(events)
    found = {}
    for fields in csv.reader(io.StringIO(text), delimiter=';'):
        if not fields or not any(field.strip() for field in fields) or fields[0].lstrip().startswith('#'):
            continue
        fields = [field.strip() for field in fields]
        if len(fields) < 3:
            raise ValueError('unexpected perf stat CSV row')
        value, unit, event = fields[:3]
        if event in ('seconds time elapsed', 'seconds user', 'seconds sys'):
            continue
        reported_event = event
        # perf can restrict an unqualified event to userspace under host policy.
        # Preserve the actual domain; never silently map explicitly scoped events.
        if event not in events and event.endswith(':u') and event[:-2] in events:
            event = event[:-2]
        if event not in events or event in found:
            raise ValueError('unexpected or duplicate perf event: ' + event)
        status = {'<not supported>': 'not-supported', '<not counted>': 'not-counted'}.get(value)
        count = None if status else _number(value)
        runtime = _number(fields[3]) if len(fields) > 3 and fields[3] else None
        percent = _number(fields[4].rstrip('%')) if len(fields) > 4 and fields[4] else None
        if percent is not None and (percent > 100 or (status is None and percent == 0)):
            raise ValueError('invalid perf running percentage')
        found[event] = dict(event=event, reported_event=reported_event,
                            scope_adjusted=event != reported_event,
                            status=status or 'counted', value=count, unit=unit,
                            counter_runtime_ns=runtime, running_percent=percent,
                            multiplexed=None if percent is None else 0 < percent < 100,
                            raw_fields=fields)
    return [found.get(event, dict(event=event, reported_event=None, scope_adjusted=None,
                                  status='missing', value=None, unit=None,
                                  counter_runtime_ns=None, running_percent=None,
                                  multiplexed=None, raw_fields=[])) for event in events]


def profile_command(command, output, *, events=DEFAULT_EVENTS, timeout=60, perf='perf'):
    """Run a trusted command once under perf; preserve logs in a new directory.

    The measured scope includes all command setup and inherited child work.
    This does not select CPUs, elevate permissions, compile kernels or retry a
    workload after failed counter access. The command must not daemonize.
    """
    events = _events(events)
    if isinstance(command, (str, bytes)):
        raise TypeError('command must be an argument sequence, not shell text')
    command = list(command)
    if not command or any(not isinstance(arg, str) or not arg or '\0' in arg for arg in command):
        raise ValueError('command requires nonempty string arguments')
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('timeout must be finite and positive')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(format='aks-perf-stat', version=1, status='unavailable', command=command,
                  cwd=os.getcwd(), scope='whole-command-and-inherited-children',
                  events=list(events), counters=[], timeout_seconds=timeout,
                  platform=platform.platform(), architecture=platform.machine(),
                  cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                  perf_version=None, perf_returncode=None, perf_argv=None, perf_launched=False,
                  timed_out=False, kernel_only=False, error=None)
    executable = shutil.which(os.fspath(perf)) if platform.system() == 'Linux' else None
    stats, stdout, stderr = (output / name for name in ('perf.csv', 'stdout.log', 'stderr.log'))
    if executable is None:
        report['error'] = 'Linux perf executable is unavailable; command was not launched'
    else:
        executable = str(Path(executable).resolve())
        report['perf_executable'] = executable
        env = dict(os.environ, LC_ALL='C', LANG='C', PERF_PAGER='cat')
        args = [executable, 'stat', '--no-big-num', '-x', ';', '-o', str(stats),
                '-e', ','.join(events), '--', *command]
        report['perf_argv'] = args
        process = None
        started = time.perf_counter_ns()
        try:
            version = subprocess.run([executable, '--version'], capture_output=True, env=env, timeout=5)
            report['perf_version'] = version.stdout.decode('utf-8', errors='replace').strip()
            with stdout.open('xb') as out, stderr.open('xb') as err:
                process = subprocess.Popen(args, stdout=out, stderr=err, env=env, start_new_session=True)
                report['perf_launched'] = True
                try:
                    process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    report['timed_out'] = True
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
            report['perf_returncode'] = process.returncode
            report['counters'] = parse_perf_stat(stats.read_text(encoding='utf-8'), events) if stats.exists() else parse_perf_stat('', events)
            report['status'] = ('timed-out' if report['timed_out'] else 'failed' if process.returncode else
                                'complete' if all(row['status'] == 'counted' for row in report['counters']) else 'incomplete')
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            report.update(status='failed', error=str(error))
        except BaseException:
            if process is not None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            raise
        finally:
            if process is not None and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            report['wrapper_elapsed_ns'] = time.perf_counter_ns() - started
    report['artifacts'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in (stats, stdout, stderr) if path.is_file()}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return report
