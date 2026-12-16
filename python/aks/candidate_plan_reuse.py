"""Bounded compiler-owned reuse of successful complete-grid plan metadata."""
from collections import OrderedDict
from copy import deepcopy
from dataclasses import asdict
import json
import hashlib
import os
from threading import RLock

_MAX_ENTRIES = 8
_MAX_BYTES = 8 << 20


class CandidatePlanCache:
    """No tensors, worker handles, graph objects or numerical artifacts are kept."""
    def __init__(self):
        self._entries = OrderedDict()
        self._bytes = 0
        self._lock = RLock()
        self._pid = os.getpid()

    def get(self, key):
        if key is None or os.getpid() != self._pid:
            return None
        with self._lock:
            value = self._entries.get(key)
            if value is None:
                return None
            self._entries.move_to_end(key)
            return deepcopy(value[0])

    def remember(self, key, report):
        if key is None or os.getpid() != self._pid:
            return
        from .compilation_reuse import _retained_size
        size = _retained_size((key, report), _MAX_BYTES - 256)
        if size is None:
            return
        size += 256
        copied = deepcopy(report)
        with self._lock:
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._bytes -= previous[1]
            while self._entries and (len(self._entries) >= _MAX_ENTRIES or
                                     self._bytes + size > _MAX_BYTES):
                _, (_, removed) = self._entries.popitem(last=False)
                self._bytes -= removed
            self._entries[key] = copied, size
            self._bytes += size


def key(function, graph, returns, grid, storage, shared_runtime, planning_budget):
    """Called after current source tracing and the actual grid callback resolve."""
    from .runtime import Compiler
    compiler = function.compiler
    if type(compiler) is not Compiler:
        return None
    try:
        return json.dumps(dict(graph=hashlib.sha256(graph.to_json().encode()).hexdigest(), returns=returns, grid=grid,
            resources=asdict(function.resources), backend=function.backend,
            schedule=None if function.schedule is None else function.schedule.to_dict(),
            policy=None if function.policy is None else function.policy.to_dict(),
            storage=asdict(storage), shared_runtime=shared_runtime,
            planning_budget=None if planning_budget is None else asdict(planning_budget),
            toolchain=compiler.identity, compiler=compiler.toolchain.compiler,
            flags=compiler.toolchain.flags), sort_keys=True, separators=(',',':'),
            allow_nan=False)
    except (TypeError, ValueError):
        # Custom, nonserializable inspection context keeps the ordinary path.
        return None
