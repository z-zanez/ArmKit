"""Reusable explicitly placed staging for compiled serial or managed kernels."""

import os
import threading
from dataclasses import dataclass

import numpy as np

from .memory import NumaBufferPool
from .parallel import ParallelExecutable
from .runtime import Executable, NativeExecutable, PreparedCall


@dataclass(frozen=True)
class TransferPlacement:
    """Select buffers staged in the pool; all other tensors stay with the caller.

    None selects all inputs/outputs; an empty tuple selects none. Caller
    workspace requires an explicitly supplied array, even for zero scratch.
    This describes placement, not a prediction that copying will be profitable.
    """

    inputs: tuple | None = None
    outputs: tuple | None = None
    workspace: str = 'pool'

    def __post_init__(self):
        if self.inputs is not None and (type(self.inputs) is not tuple
                or any(type(name) is not str or not name for name in self.inputs)
                or len(set(self.inputs)) != len(self.inputs)):
            raise ValueError('staged inputs must be a tuple of unique names or None')
        if self.outputs is not None and (type(self.outputs) is not tuple
                or any(type(index) is not int or index < 0 for index in self.outputs)
                or len(set(self.outputs)) != len(self.outputs)):
            raise ValueError('staged outputs must be a tuple of unique nonnegative indices or None')
        if self.workspace not in ('pool', 'caller'):
            raise ValueError('workspace placement must be pool or caller')


class PreparedTransfer:
    """Own staging until the plan and all submitted operations release it.

    Preparation allocates but does not copy or execute. Public inputs/outputs
    retain their original buffers; each submission refreshes every staged input
    and writes every staged output back. Unstaged tensors are used directly.
    No implicit weight caching is used.
    """

    __slots__ = ('_call', '_inputs', '_outputs', '_buffers', '_signatures', '_pid', '_lock', '_events',
                 '_placement', '_input_copies', '_output_copies', '_input_writebacks')

    def __init__(self, executable, memory_pool, *, outputs=None, placement=None, workspace=None,
                 buffer_checks='python', dispatch='ctypes', **inputs):
        if type(executable) is NativeExecutable: executable = executable.executable
        if type(executable) not in (Executable, ParallelExecutable):
            raise TypeError('transfer preparation requires a compiled executable')
        if not isinstance(memory_pool, NumaBufferPool):
            raise TypeError('transfer preparation requires a NumaBufferPool')
        if type(executable) is Executable and (buffer_checks != 'python' or dispatch != 'ctypes'):
            raise ValueError('native managed entry options require a parallel executable')
        if placement is None: placement = TransferPlacement()
        if type(placement) is not TransferPlacement:
            raise TypeError('placement must be a TransferPlacement')
        names = tuple(node.attr('name') for node in executable.kernel.inputs)
        selected_inputs = names if placement.inputs is None else placement.inputs
        selected_outputs = tuple(range(len(executable.kernel.outputs))) if placement.outputs is None else placement.outputs
        if not set(selected_inputs) <= set(names) or any(i >= len(executable.kernel.outputs) for i in selected_outputs):
            raise ValueError('placement names or output indices do not belong to the kernel')
        if placement.workspace == 'caller' and workspace is None:
            raise ValueError('caller workspace placement requires an explicit workspace array')
        if placement.workspace == 'pool' and workspace is not None:
            raise ValueError('explicit workspace requires caller workspace placement')
        if any(type(a) is not np.ndarray or not a.flags.c_contiguous for a in inputs.values()):
            raise TypeError('transfer inputs must be plain C-contiguous NumPy arrays')
        if placement.workspace == 'pool':
            workspace = memory_pool.zeros(executable.workspace_bytes, np.uint8)
        arrays, outputs, workspace = Executable._prepare_buffers(executable, inputs, outputs, workspace)
        if any(type(a) is not np.ndarray for a in outputs):
            raise TypeError('transfer outputs must be plain NumPy arrays')
        staged_inputs = {name: memory_pool.zeros(array.shape, array.dtype) if name in selected_inputs else array
                         for name, array in zip(names, arrays)}
        staged_outputs = tuple(memory_pool.zeros(a.shape, a.dtype) if i in selected_outputs else a
                               for i, a in enumerate(outputs))
        if type(executable) is ParallelExecutable:
            call = executable.prepare_launch(**staged_inputs, outputs=staged_outputs, workspace=workspace,
                                             buffer_checks=buffer_checks, dispatch=dispatch)
        else:
            call = executable.prepare(**staged_inputs, outputs=staged_outputs, workspace=workspace)
        self._call, self._inputs, self._outputs = call, tuple(arrays), tuple(outputs)
        self._input_copies = tuple(i for i, name in enumerate(names) if name in selected_inputs)
        self._output_copies = tuple(i for i in range(len(outputs)) if i in selected_outputs)
        from .access import input_accesses
        self._input_writebacks = tuple(i for i, record in enumerate(input_accesses(executable.kernel))
                                      if record.write and i in self._input_copies)
        self._placement = TransferPlacement(tuple(names[i] for i in self._input_copies),
                                            self._output_copies, placement.workspace)
        self._buffers = (*self.inputs, *self.outputs, *call.inputs, *call.outputs, workspace)
        self._signatures = tuple(PreparedCall._signature(a) for a in self._buffers)
        self._pid, self._lock, self._events = os.getpid(), threading.Lock(), ()

    @property
    def inputs(self): return self._inputs

    @property
    def outputs(self): return self._outputs

    @property
    def placement(self): return self._placement

    @property
    def reads(self):
        # Whole-buffer writeback also preserves bytes not touched by a scalar store.
        return self.inputs

    @property
    def writes(self):
        from .access import bound_accesses
        return bound_accesses(self._call.executable.kernel, self.inputs, self.outputs)[1]

    @property
    def operation_count(self): return len(self._input_copies) + len(self._output_copies) + len(self._input_writebacks) + 1

    @property
    def copy_bytes(self):
        return (sum(self.inputs[i].nbytes for i in (*self._input_copies, *self._input_writebacks)) +
                sum(self.outputs[i].nbytes for i in self._output_copies))

    def _check_process(self):
        if os.getpid() != self._pid: raise RuntimeError('prepare a new transfer plan after fork')

    def _validate(self):
        self._check_process()
        if tuple(PreparedCall._signature(a) for a in self._buffers) != self._signatures:
            raise ValueError('transfer-plan buffer metadata changed; prepare a new plan')
