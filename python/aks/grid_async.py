"""Guarded source submissions to the existing asynchronous runtime."""

import os
import sys

from .async_runtime import _Request
from .dlpack_jit import _DLPackCall
from .function_bundle import _LoadedCall
from .jit import PreparedFunction
from .source_grid import PreparedGrid, _GridLaunch


class _Submission:
    def __init__(self, prepared, validation):
        self.outer = prepared
        self.prepared = prepared.prepared if type(prepared) is _LoadedCall else prepared
        if type(self.prepared) not in (PreparedFunction, PreparedGrid) or self.prepared.compiled is None:
            raise TypeError('source async submission requires a live prepared source function')
        self.pid, self.validation = os.getpid(), validation
        self.wrapper = self.prepared.native_call
        self.torch = None
        module = sys.modules.get('aks.torch_jit')
        if module is not None and type(self.wrapper) is module._TorchCall:
            import torch
            self.torch = torch
            self.grad, self.inference = torch.is_grad_enabled(), torch.is_inference_mode_enabled()
            self.wrapper._validate()
            self.launch = self.wrapper.native
        elif type(self.wrapper) is _DLPackCall:
            self.wrapper._check()
            self.launch = self.wrapper.native
        else:
            self.launch = self.wrapper
        self.binding = None
        if type(self.prepared) is PreparedGrid:
            if type(self.launch) is not _GridLaunch:
                raise TypeError('source async submission requires a live prepared grid')
            self.batch = self.launch.batch
            self.pool = None if self.batch is None else self.batch.pool
            self.reads, self.writes = self.launch.reads, self.launch.writes
            self.caller_cpu = None
        else:
            from .source_async import NativeSourceBinding
            self.binding = NativeSourceBinding(self.launch)
            self.pool = self.binding.pool
            self.reads, self.writes = self.binding.reads, self.binding.writes
            self.caller_cpu = self.binding.caller_cpu
        self.cpus = None if self.pool is None else tuple(self.pool.cpus)
        self.check()

    def check(self):
        # This runs under the async condition as well as on the worker. Do not
        # acquire source/call locks held by a running computation here.
        if os.getpid() != self.pid or os.getpid() != self.prepared._pid:
            raise RuntimeError('source submissions cannot be used after fork')
        if self.prepared._state.closed or self.prepared.native_call is not self.wrapper:
            raise RuntimeError('prepared source call is closed or changed')
        if type(self.outer) is _LoadedCall and (self.outer._closed or self.outer.prepared is not self.prepared):
            raise RuntimeError('loaded source call is closed or changed')
        owner = self.prepared.compiled.function
        owner = getattr(owner, '_owner', owner)
        if os.getpid() != owner._pid: raise RuntimeError('source owner cannot be used after fork')
        if owner._closed: raise RuntimeError('source owner is closed')
        if self.binding is None and self.launch.batch is not self.batch:
            raise ValueError('prepared grid batch changed; prepare again')
        if self.wrapper is not self.launch and self.wrapper.native is not self.launch:
            raise ValueError('prepared source framework binding changed; prepare again')
        if self.pool is not None:
            self.pool._check_process()
            if tuple(self.pool.cpus) != self.cpus:
                raise ValueError('source pool CPU configuration changed; prepare again')
            if self.pool._closing or not self.pool._pointer:
                raise RuntimeError('source pool is closed')
        if self.torch is not None: self.wrapper._validate(check_grad=False)
        elif type(self.wrapper) is _DLPackCall: self.wrapper._check()
        if self.binding is None: self.launch._validate()
        else: self.binding.check()
        if self.validation is not None: self.validation()

    def __call__(self):
        if self.torch is None:
            self.outer()
        else:
            with self.torch.inference_mode(self.inference), self.torch.set_grad_enabled(self.grad):
                self.outer()


def describe_grid(prepared, after=(), *, parents=(), validation=None):
    submission = _Submission(prepared, validation)
    return (_Request('compute', submission.reads, submission.writes, tuple(after),
                     call=submission, caller_cpu=submission.caller_cpu,
                     parents=parents, validation=submission.check), submission.pool)
