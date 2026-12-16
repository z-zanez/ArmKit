"""Native access descriptions for guarded ordinary source-function submissions."""

from .composition import PreparedComposition
from .function_bundle import _ProgramCall
from .parallel import PreparedLaunch
from .pool import PreparedGraph, PreparedReadyGraph
from .runtime import PreparedCall


class NativeSourceBinding:
    def __init__(self, launch):
        self.launch = launch
        self.program = launch.native if type(launch) is _ProgramCall else None
        self.graph = None
        if type(launch) in (PreparedCall, PreparedLaunch):
            self.calls = (launch,)
            self.pool = launch._batch.pool if type(launch) is PreparedLaunch else None
        elif type(launch) in (PreparedComposition, _ProgramCall):
            self.graph = launch.graph
            if type(self.graph) not in (PreparedGraph, PreparedReadyGraph):
                raise TypeError('source async composition requires a prepared native graph')
            self.calls, self.pool = self.graph.calls, self.graph.pool
        else:
            raise TypeError('source async submission requires a native call, launch or composition')
        self.guards = tuple(c._guard if type(c) is PreparedLaunch else c for c in self.calls)
        self.launches = tuple((c, c._batch, c._policy) for c in self.calls if type(c) is PreparedLaunch)
        self.reads = tuple(a for guard in self.guards for a in guard.reads)
        self.writes = tuple(a for guard in self.guards for a in (*guard.writes, guard.workspace))
        self.caller_cpu = None
        if self.pool is not None and type(self.graph) is not PreparedReadyGraph:
            caller = (any(policy == 'caller' for _, _, policy in self.launches) or
                      type(self.graph) is PreparedGraph and 'caller' in self.graph.policies)
            if caller: self.caller_cpu = self.pool.cpus[0]
        self.check()

    def check(self):
        # Queue-time validation must not take locks held by native execution.
        if self.program is not None:
            if self.launch.native is not self.program:
                raise ValueError('loaded source program binding changed')
            self.program._check_process()
            if self.program._closed: raise RuntimeError('loaded source program is closed')
            if any(PreparedCall._signature(self.program._bindings[n]) != signature
                   for n, signature in self.program._signatures.items()):
                raise ValueError('program public buffer metadata changed')
        if self.graph is not None:
            if self.launch.graph is not self.graph or self.graph.calls != self.calls or self.graph.pool is not self.pool:
                raise ValueError('source composition graph changed; prepare again')
            self.graph._validate_metadata()
        for launch, batch, policy in self.launches:
            if launch._batch is not batch or launch._policy != policy or batch.pool is not self.pool:
                raise ValueError('source managed launch changed; prepare again')
            batch._validate_metadata()
        for guard in self.guards:
            guard._validate(None if self.pool is None else self.pool.target)
