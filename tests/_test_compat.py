"""Test resource ownership on all supported Python versions."""
from contextlib import ExitStack


def enter_context(case, manager):
    stack = ExitStack()
    value = stack.enter_context(manager)
    case.addCleanup(stack.close)
    return value
