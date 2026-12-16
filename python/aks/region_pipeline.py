"""Static operand-pipeline budget for packed matrices in control-flow regions."""


def eligible(node, schedule, target):
    if node.op not in {'matmul', 'batched_matmul'}:
        return False
    group = {'i8': 4, 'f16': 2, 'bf16': 2}.get(node.args[0].dtype.value)
    if group is None or not target.sme_bits:
        return False
    lanes = target.sme_bits // 32
    # Require four existing K blocks to amortize pipeline startup/draining.
    # Four rotating banks (three pending plus one arriving) need at most
    # twenty vectors, leaving room for predicates and matrix export work.
    return (node.args[0].shape[-1] >= max(8 * group, 4 * schedule.tile[2])
            and min(node.shape[-2:]) >= lanes
            and schedule.tile[0] // lanes + schedule.tile[1] // lanes <= 5)
