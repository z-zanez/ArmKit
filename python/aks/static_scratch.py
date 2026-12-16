"""Private scratch slots for a managed static task partition."""
import ctypes

import numpy as np

from .pool import _Stage, _Task, _validate_parallel_accesses
from .runtime import Executable, PreparedCall, workspace_layout


def static_task_groups(count, workers):
    per, extra = divmod(count, workers)
    first = 0
    for worker in range(workers):
        end = first + per + (worker < extra)
        yield range(first, end)
        first = end


class StaticScratchBatch:
    def __init__(self, executable, inputs, outputs, workspace):
        self.pool = executable.pool
        workers = len(self.pool.cpus)
        tasks = executable.plan.tasks
        groups = tuple(static_task_groups(len(tasks), workers))

        def requirement(arrays, destinations):
            nonlocal sizes, offsets
            _, _, sizes = executable._bound_workspace_layout(inputs, destinations)
            offsets, total = workspace_layout(max(sizes[i] for i in group) for group in groups)
            return total

        sizes = offsets = ()
        arrays, outputs, workspace = Executable._prepare_buffers(executable, inputs, outputs,
            workspace, workspace_requirement=requirement)
        self.guard = PreparedCall(executable, arrays, outputs, workspace)
        storage = workspace.reshape(-1).view(np.uint8)
        calls = []
        for offset, group in zip(offsets, groups):
            for index in group:
                task = tasks[index]
                calls.append(executable.children[index].prepare(**task.bind(inputs),
                    outputs=tuple(executable.plan.output_view(a, task) for a in outputs),
                    workspace=storage[offset:offset+sizes[index]]))
        # Parent validation excludes all tensor/scratch overlap. Distinct
        # groups own disjoint slots; tensor dependencies still require checking.
        _validate_parallel_accesses([(c.reads, c.writes) for c in calls])
        self._calls = tuple(calls)
        self._tasks = (_Task * len(calls))(*(_Task(ctypes.cast(c.executable._call, ctypes.c_void_p),
            c._inputs, c._outputs, c._strides, c.workspace.ctypes.data) for c in calls))
        # A containing graph may use dynamic scheduling or merge other tasks
        # into a stage. Keep one descriptor per scratch owner in each wave.
        self._waves = []
        for pos in range(len(groups[0])):
            wave = [self._tasks[g[pos]] for g in groups if pos < len(g)]
            self._waves.append((_Task * len(wave))(*wave))
        self._native_stages = (_Stage * len(self._waves))(
            *(_Stage(wave, len(wave), 0) for wave in self._waves))
