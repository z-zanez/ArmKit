"""Single-NUMA token dispatch and unpadded expert products from ordinary JIT source."""
from aks import arange, jit, static_range


@jit
def dispatch(tokens, expert_ids, num_experts):
    """Valid expert IDs have shape [tokens, routes]. Ends are exclusive row offsets."""
    flat = expert_ids.reshape(-1)
    _, order = flat.sort()
    counts = flat.reshape(-1, 1).eq(arange(num_experts)).cast('i32').sum(0)
    return tokens.take(order // expert_ids.shape[1], axis=0), order, counts.cumsum(0)


@jit
def grouped(inputs, weights):
    """Pass one zero-copy row view and one weight matrix per expert, in expert order."""
    outputs = ()
    for expert in static_range(len(inputs)):
        outputs = outputs + (inputs[expert] @ weights[expert],)
    return outputs
