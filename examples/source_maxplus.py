"""Forward Viterbi scores for a dense state-transition matrix."""
from aks import jit


@jit
def viterbi_scores(emissions, transition, initial):
    scores = initial
    for step in range(emissions.shape[0]):
        candidates = scores.reshape(initial.shape[0], 1) + transition
        scores = candidates.max(0) + emissions[step]
    return scores
