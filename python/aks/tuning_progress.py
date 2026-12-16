"""Private, search-scoped progress outside measured execution intervals."""
from contextlib import contextmanager
from contextvars import ContextVar

_observer = ContextVar('aks_tuning_observer', default=None)


@contextmanager
def observe(callback):
    token = _observer.set(callback)
    try:
        yield
    finally:
        _observer.reset(token)


def notify(index, phase):
    callback = _observer.get()
    if callback is not None:
        callback(dict(candidate=index, phase=phase))
