"""Export existing asynchronous completion timestamps without instrumentation."""

import os

from .async_runtime import CompletionEvent, TransferRun


def _overlap(first, second):
    i, j, total = 0, 0, 0
    while i < len(first) and j < len(second):
        a, b = first[i], second[j]
        total += max(0, min(a[1], b[1]) - max(a[0], b[0]))
        if a[1] <= b[1]:
            i += 1
        else:
            j += 1
    return total


def async_trace(events):
    """Return Chrome Trace JSON for completed events from one AsyncRuntime.

    Accept a TransferRun or an iterable of CompletionEvent objects. This does
    not wait, launch work or retain tensor buffers. A caller must first drain
    its events, including after failure. Logical service lanes are shown, not
    individual native-pool worker threads or device-side instruction times.
    """
    run = events if isinstance(events, TransferRun) else None
    events = tuple(run.events if run is not None else events)
    if any(type(event) is not CompletionEvent for event in events):
        raise TypeError('trace requires completion events, not detached records')
    if events and any(event._owner is not events[0]._owner for event in events):
        raise ValueError('trace events must belong to the same asynchronous runtime')
    # Public record access preserves the runtime's process/fork guard. Terminal
    # events no longer change, so completed snapshots need no runtime-wide lock.
    records = run.records if run is not None else [event.record for event in events]
    ids = [record['index'] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate completion event in trace')
    records.sort(key=lambda record: record['index'])
    lanes = {'copy': 1, 'compute': 2}
    intervals = {lane: [] for lane in lanes}
    indexed = {record['index']: record for record in records}
    for record in records:
        if record['state'] not in ('succeeded', 'failed', 'cancelled'):
            raise ValueError('trace requires completed events; drain the run first')
        if record['lane'] not in lanes:
            raise ValueError('unknown asynchronous service lane')
        submitted, started, finished = (record[key] for key in ('submitted_ns', 'started_ns', 'finished_ns'))
        if any(type(value) is not int or value < 0 for value in (submitted, finished)):
            raise ValueError('missing or invalid terminal timestamps')
        if started is None:
            if record['state'] != 'cancelled' or finished < submitted:
                raise ValueError('only pre-execution cancellation may omit a start time')
        elif (type(started) is not int or not submitted <= started <= finished
              or record['state'] == 'cancelled'):
            raise ValueError('inconsistent asynchronous timestamp order')
        else:
            intervals[record['lane']].append((started, finished))
        if len(set(record['dependencies'])) != len(record['dependencies']):
            raise ValueError('duplicate dependency')
        for dependency in record['dependencies']:
            if type(dependency) is not int or not 0 <= dependency < record['index']:
                raise ValueError('invalid dependency index')
    for spans in intervals.values():
        spans.sort()
        if any(first[1] > second[0] for first, second in zip(spans, spans[1:])):
            raise ValueError('events overlap on a serial service lane')
    origin = min((record['submitted_ns'] for record in records), default=0)
    pid = os.getpid()
    trace = []
    for lane, tid in lanes.items():
        trace.append(dict(name='thread_name', ph='M', pid=pid, tid=tid,
                          args={'name': 'AKS ' + lane + ' service lane'}))
        trace.append(dict(name='thread_sort_index', ph='M', pid=pid, tid=tid, args={'sort_index': tid}))
    external = []
    queue_wait = 0
    for record in records:
        index, lane = record['index'], record['lane']
        submitted, started, finished = (record[key] for key in ('submitted_ns', 'started_ns', 'finished_ns'))
        metadata = {key: record[key] for key in ('index', 'state', 'bytes', 'dependencies', 'error')}
        metadata.update({key: record[key] for key in ('group', 'role') if key in record})
        label = str(record.get('role', lane)) + ' #' + str(index)
        endpoint = started if started is not None else finished
        queue_wait += endpoint - submitted
        trace.extend([
            dict(name='queue wait', cat='aks.queue', ph='b', id='queue-' + str(index),
                 pid=pid, tid=lanes[lane], ts=(submitted - origin) / 1000, args=metadata),
            dict(name='queue wait', cat='aks.queue', ph='e', id='queue-' + str(index),
                 pid=pid, tid=lanes[lane], ts=(endpoint - origin) / 1000)])
        if started is None:
            trace.append(dict(name=label + ' cancelled', cat='aks.execution', ph='i', s='t',
                              pid=pid, tid=lanes[lane], ts=(finished - origin) / 1000, args=metadata))
        else:
            trace.append(dict(name=label, cat='aks.execution', ph='X', pid=pid, tid=lanes[lane],
                              ts=(started - origin) / 1000, dur=(finished - started) / 1000, args=metadata))
        for dependency in record['dependencies']:
            parent = indexed.get(dependency)
            if parent is None:
                external.append(dict(source=dependency, destination=index))
                continue
            if started is None:
                continue
            if parent['state'] != 'succeeded' or parent['finished_ns'] > started:
                raise ValueError('execution precedes successful dependency completion')
            common = dict(name='dependency', cat='aks.dependencies', id=f'{dependency}:{index}', pid=pid)
            trace.append(dict(common, ph='s', tid=lanes[parent['lane']],
                              ts=(parent['finished_ns'] - origin) / 1000))
            trace.append(dict(common, ph='f', bp='e', tid=lanes[lane], ts=(started - origin) / 1000))
    totals = {lane: sum(stop - start for start, stop in spans) for lane, spans in intervals.items()}
    return dict(traceEvents=trace, displayTimeUnit='ns', otherData=dict(
        format='aks-async-trace', version=1, clock='perf_counter_ns', origin_ns=origin,
        scope='host-service-lanes', measured=True, hardware_counters=False,
        native_worker_timeline=False, records=records, external_dependencies=external,
        summary=dict(selected_events=len(records),
                     states={state: sum(record['state'] == state for record in records)
                             for state in ('succeeded', 'failed', 'cancelled')},
                     selected_span_ns=max((record['finished_ns'] for record in records), default=0) - origin,
                     lane_execution_ns=totals, summed_queue_wait_ns=queue_wait,
                     copy_compute_overlap_ns=_overlap(intervals['copy'], intervals['compute']))))
