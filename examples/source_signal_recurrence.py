"""Signal filters use the same ordered-state representation as column solvers."""
from aks import jit


@jit
def low_pass(initial, signal):
    state = initial
    for sample in range(1, signal.shape[0]):
        state = state.updated(sample, state[sample - 1] * .75 + signal[sample - 1] * .25)
    return state


@jit
def coupled_filter(first, second, signal):
    left = first
    right = second
    for sample in range(1, signal.shape[0]):
        next_left = left[sample - 1] * .75 + right[sample - 1] * .125 + signal[sample - 1]
        next_right = right[sample - 1] * .5 + next_left * .25
        left = left.updated(sample, next_left)
        right = right.updated(sample, next_right)
    return left, right
