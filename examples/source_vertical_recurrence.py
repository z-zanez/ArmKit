"""Ordered atmospheric recurrence written with immutable source-level updates."""
from aks import jit


@jit
def omega(initial, correction, weights, divergence, tendency, mass, scale):
    state = initial
    for level in range(1, initial.shape[0]):
        value = state[level - 1] - weights[level - 1] * (
            tendency + divergence[level - 1] + mass) / scale
        state = state.updated(level, value)
    return state - correction


@jit
def coefficients(initial, zero, lower, diagonal, upper):
    alpha = initial
    gamma = zero
    for level in range(1, initial.shape[0]):
        inverse = 1. / (diagonal[level - 1] - lower[level - 1] * gamma[level - 1])
        alpha = alpha.updated(level, inverse)
        gamma = gamma.updated(level, upper[level - 1] * inverse)
    return lower, alpha, gamma


@jit
def tridiagonal(lower, diagonal, upper, right, zero):
    pivot = diagonal
    gamma = zero
    solution = right / diagonal
    for level in range(1, diagonal.shape[0]):
        factor = upper[level - 1] / pivot[level - 1]
        value = diagonal[level] - lower[level] * factor
        pivot = pivot.updated(level, value)
        gamma = gamma.updated(level, factor)
        solution = solution.updated(level, (right[level] - lower[level] * solution[level - 1]) / value)
    for reverse in range(diagonal.shape[0] - 2, -1, -1):
        solution = solution.updated(reverse, solution[reverse] - gamma[reverse + 1] * solution[reverse + 1])
    return solution
