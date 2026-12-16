"""Bounded task-level native worker timelines exported as Chrome Trace JSON."""

import ctypes
import os
import threading

from .pool import NativePool, PoolError


class _Record(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ('submission', 'task', 'started_ns', 'finished_ns')] + [
        ('tid', ctypes.c_int64), ('cpu', ctypes.c_int32), ('status', ctypes.c_int32)]


class _Summary(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ('count', 'dropped', 'submissions', 'started_ns', 'finished_ns')]


def _format(records, summary, workers, pid):
    origin = summary['started_ns']
    if not origin or summary['finished_ns'] < origin:
        raise ValueError('native trace clock failed')
    trace = []
    tids = {worker['tid'] for worker in workers}
    last = {}
    for record in sorted(records, key=lambda row: (row['tid'], row['started_ns'])):
        start, end, tid = record['started_ns'], record['finished_ns'], record['tid']
        if not origin <= start <= end <= summary['finished_ns'] or start < last.get(tid, 0):
            raise ValueError('invalid native task timestamps')
        last[tid] = end
        trace.append(dict(name=f"submission {record['submission']} task {record['task']}",
                          cat='aks.native-task', ph='X', pid=pid, tid=tid,
                          ts=(start-origin)/1000, dur=(end-start)/1000,
                          args=dict(record, role='worker' if tid in tids else 'caller')))
    for tid in sorted(last):
        trace.append(dict(name='thread_name', ph='M', pid=pid, tid=tid,
                          args={'name': ('AKS worker ' if tid in tids else 'AKS caller ') + str(tid)}))
    return dict(traceEvents=trace, displayTimeUnit='ns', otherData=dict(
        format='aks-native-pool-trace', version=1, scope='native-dispatch-tasks',
        clock='CLOCK_MONOTONIC', origin_ns=origin, summary=summary, records=records,
        workers=workers, truncated=bool(summary['dropped']), instrumented=True,
        hardware_counters=False, nested_regions='aggregate-task'))


class PoolTrace:
    """One-shot context; report remains available even if a traced task fails.

    Begin/end must run on the same thread. All pool submissions during the
    capture are included. End serializes with active submissions; drain async
    producers before leaving the context to define the intended capture window.
    """

    def __init__(self, pool, *, capacity=4096):
        if not isinstance(pool, NativePool):
            raise TypeError('trace requires a NativePool')
        if type(capacity) is not int or not 1 <= capacity <= 1000000:
            raise ValueError('trace capacity must be between 1 and 1000000 tasks')
        self.pool, self.capacity = pool, capacity
        self.report, self.records, self.summary = None, None, None
        self._entered = False

    def __enter__(self):
        if self._entered:
            raise RuntimeError('pool traces are one-shot')
        pool = self.pool
        with pool._borrow():
            if not all(hasattr(pool._handle, name) for name in ('aks_pool_trace_begin', 'aks_pool_trace_end')):
                raise NotImplementedError('this exported pool predates native tracing')
            self._storage = (_Record * self.capacity)()
            self._owner = threading.get_ident()
            self._pid = os.getpid()
            self._workers = list(pool.workers)
            with pool._condition:
                if pool._closing:
                    raise RuntimeError('pool is closing')
                if getattr(pool, '_trace_capture', None) is not None:
                    raise RuntimeError('pool already has an active trace')
                pool._trace_capture = self
            begin, end = pool._handle.aks_pool_trace_begin, pool._handle.aks_pool_trace_end
            begin.argtypes, begin.restype = [ctypes.c_void_p, ctypes.c_uint64], ctypes.c_int
            end.argtypes, end.restype = [ctypes.c_void_p, ctypes.POINTER(_Record), ctypes.c_uint64,
                                        ctypes.POINTER(_Summary)], ctypes.c_int
            try:
                status = begin(pool._pointer, self.capacity)
                if status:
                    raise PoolError(status)
            except BaseException:
                with pool._condition:
                    pool._trace_capture = None
                raise
            self._entered = True
        return self

    def __exit__(self, *_):
        pool = self.pool
        pool._check_process()
        if threading.get_ident() != self._owner:
            raise RuntimeError('finish the pool trace on its starting thread')
        if self.report is not None:
            raise RuntimeError('pool trace already finished')
        with pool._borrow():
            summary = _Summary()
            status = pool._handle.aks_pool_trace_end(pool._pointer, self._storage, self.capacity, ctypes.byref(summary))
            if status:
                raise PoolError(status)
            with pool._condition:
                pool._trace_capture = None
        self.summary = {key: getattr(summary, key) for key, _ in _Summary._fields_}
        self.records = [{key: getattr(record, key) for key, _ in _Record._fields_}
                        for record in self._storage[:summary.count]]
        del self._storage
        self.report = _format(self.records, self.summary, self._workers, self._pid)
        return False
