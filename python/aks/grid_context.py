"""Trace-time program coordinates for an explicitly launched source grid."""

from contextlib import contextmanager
import contextvars

from .ir import input_tensor


_ACTIVE_GRID = contextvars.ContextVar('aks_active_grid', default=None)
PREFIX = '\x00grid_id_'


def validate_grid(grid):
    if type(grid) is int: grid = (grid,)
    if (not isinstance(grid, (tuple, list)) or not 1 <= len(grid) <= 3 or
            any(type(n) is not int or not 0 <= n <= 2**31 - 1 for n in grid)):
        raise ValueError('grid requires one to three nonnegative INT32 dimensions')
    return tuple(grid)


@contextmanager
def grid_scope(grid):
    coordinates = {PREFIX + str(axis): input_tensor('_aks_grid_id_' + str(axis), (), 'i32')
                   for axis in range(len(grid))}
    token = _ACTIVE_GRID.set((grid, coordinates))
    try: yield
    finally: _ACTIVE_GRID.reset(token)


def coordinates():
    active = _ACTIVE_GRID.get()
    return {} if active is None else active[1]


@contextmanager
def captured_grid(env):
    active = _ACTIVE_GRID.get()
    if active is None:
        yield
        return
    token = _ACTIVE_GRID.set((active[0], {key: env[key] for key in active[1]}))
    try: yield
    finally: _ACTIVE_GRID.reset(token)


def _axis(axis):
    active = _ACTIVE_GRID.get()
    if active is None: raise ValueError('program coordinates require a kernel[grid] launch')
    if type(axis) is not int or not 0 <= axis < len(active[0]):
        raise ValueError('program axis must be a compile-time integer within the launch grid')
    return active


def program_id(axis=0):
    """Return this program's INT32 coordinate on one launch-grid axis."""
    return _axis(axis)[1][PREFIX + str(axis)]


def num_programs(axis=0):
    """Return the compile-time extent of one launch-grid axis."""
    return _axis(axis)[0][axis]
