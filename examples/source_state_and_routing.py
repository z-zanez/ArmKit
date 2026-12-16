"""Two single-NUMA kernels written using the ordinary ArmKit source interface."""
from aks import jit


@jit
def selective_scan(u, delta, a, b, c, initial, output):
    """Use positive step sizes, return the output series and final FP32 state."""
    state = initial
    for step in range(u.shape[0]):
        dt = delta[step].cast('f32').reshape(u.shape[1], 1)
        drive = dt * u[step].cast('f32').reshape(u.shape[1], 1)
        state = (dt * a).exp() * state + drive * b[step].cast('f32')
        output = output.updated(step, (state * c[step].cast('f32')).sum(1))
    return output, state


@jit
def combine_experts(rows, indices, weights):
    """Combine expert output rows for each token using the router's weights."""
    selected = rows.take(indices, axis=0).cast('f32')
    return (selected * weights.reshape(indices.shape[0], indices.shape[1], 1)).sum(1)
