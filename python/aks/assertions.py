"""Ordered runtime checks carried by scalar dependency tokens."""

import hashlib

from .ir import Tensor, as_tensor
from .types import DType


def assertion_status(message, location):
    payload = (location + '\0' + message).encode('utf-8')
    return 0x40000000 | (int.from_bytes(hashlib.sha256(payload).digest()[:4], 'big') & 0x3fffffff)


def assertion(previous, predicate, message, location):
    if not isinstance(previous, Tensor) or previous.shape or previous.dtype != DType.I32:
        raise TypeError('assertion dependency must be a scalar INT32 token')
    predicate = as_tensor(predicate, 'bool')
    if predicate.shape or predicate.dtype != DType.BOOL:
        raise TypeError('assertion condition must be a scalar Boolean tensor')
    if type(message) is not str or type(location) is not str:
        raise TypeError('assertion message and location must be static strings')
    return Tensor('assertion', previous.type, (previous, predicate),
                  (('message', message), ('location', location)))


def after(token, value):
    if not isinstance(token, Tensor) or token.shape or token.dtype != DType.I32:
        raise TypeError('effect dependency must be a scalar INT32 token')
    if not isinstance(value, Tensor): raise TypeError('effect result must be a tensor')
    return Tensor('after', value.type, (token, value))


def assertion_messages(kernel):
    messages = {}
    for node in kernel.semantic_nodes:
        if node.op != 'assertion': continue
        message, location = node.attr('message'), node.attr('location')
        status = assertion_status(message, location)
        text = f'{location}: {message}'
        if status in messages and messages[status] != text:
            raise ValueError('assertion status collision; use a different assertion message')
        messages[status] = text
    return messages


class KernelAssertionError(RuntimeError):
    """A checked kernel failure, without terminating its host or worker."""

    def __init__(self, status, message):
        self.status = status
        super().__init__(f'kernel assertion failed (status {status}): {message}')


def raise_status(kernel, status):
    message = assertion_messages(kernel).get(status)
    if message is not None: raise KernelAssertionError(status, message)
    raise RuntimeError(f'kernel returned status {status}')
