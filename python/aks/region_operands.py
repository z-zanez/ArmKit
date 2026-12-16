"""Prove private snapshot expressions can be evaluated directly while packing."""
from dataclasses import replace
import math

from .ir import input_tensor
from .sme_operand_fusion import computed_half_operand, computed_int8_operand


def operand_consumers(nodes):
    users = {}
    for node in nodes:
        for arg in node.args:
            users.setdefault(arg, set()).add(node)
    return users


def _bound_ordering_token(token, materialized):
    """Accept initialized scalar region inputs without hoisting their producers."""
    from .packed_reads import _eager_token

    if (token.op == 'input' and token in materialized and not token.shape
            and token.dtype.value == 'i32'):
        return True
    if token.op == 'after':
        return all(_bound_ordering_token(arg, materialized) for arg in token.args)
    return _eager_token(token)


def invariant_snapshot_views(nodes, leaders, moving, materialized, *, include_fp32=False):
    """Prove data invariance without hoisting the effects ordering each use."""
    from .loop_invariants import invariant_values
    from .region_sme import snapshot_view

    invariant = set(invariant_values(nodes, leaders, moving))
    tokens = set()
    for node in nodes:
        if node.op == 'after' and _bound_ordering_token(node.args[0], materialized):
            # The driver still emits each eager effect in topological order.
            # Only the private operand's packing is guarded at its original use.
            tokens.add(node.args[0])
            if node.args[1] in invariant:
                invariant.add(node)
        elif node.op in {'transpose', 'reshape', 'index', 'cast', 'broadcast_to'}:
            if all(arg in invariant for arg in node.args):
                invariant.add(node)
    dtypes = {'i8', 'f16', 'bf16'} | ({'f32'} if include_fp32 else set())
    return frozenset(operand for node in nodes if node.op in {'matmul', 'batched_matmul'}
        and node.args[0].dtype.value in dtypes
        and (node.op == 'matmul' or node.args[0].dtype.value != 'f32')
        for operand in node.args if operand in invariant
        and (node.op == 'matmul' or math.prod(operand.shape[:-2]) == 1
             or (operand is node.args[0] and math.prod(node.args[1].shape[:-2]) == 1))
        and snapshot_view(operand, materialized, tokens))


def fused_snapshot_operand(driver, operand, product):
    if len(operand.shape) < 2 or operand.dtype.value not in {'i8', 'f16', 'bf16'}:
        return False
    axis = product.args.index(operand)
    lanes = min(driver.lanes, driver.target.sme_bits // 32)
    matrix_shape = operand.shape[-2:]
    # Fully shared operands pack once outside the batch loop. Partial batch
    # broadcasts still repeat packing and must amortize their expression work.
    pack_batches = 1 if math.prod(operand.shape[:-2]) == 1 else math.prod(product.shape[:-2])
    packed_vectors = (pack_batches
                      * math.ceil(matrix_shape[axis] / lanes) * matrix_shape[1-axis])
    row_vectors = math.prod(operand.shape[:-1]) * math.ceil(matrix_shape[1] / driver.lanes)
    if packed_vectors > row_vectors:
        return False
    memo, internal = {}, set()

    def completed(token):
        if token in driver.region_values or token.op in {'constant', 'memory_anchor'}:
            return True
        if token.op == 'input' and token in driver.materialized:
            return True
        if token in getattr(driver, 'packing_completed_reads', ()) and token in driver.materialized:
            return True
        if token.op == 'memory_token':
            return completed(token.args[0])
        return token.op == 'after' and all(completed(a) for a in token.args)

    def clone(node):
        if node in memo:
            return memo[node]
        if node in driver.materialized or node in driver.region_values or node.op == 'input':
            result = input_tensor('packed_leaf_' + str(len(memo)), node.shape, node.dtype)
        elif node.op == 'constant':
            result = node
        elif node.op == 'after':
            if not completed(node.args[0]):
                raise ValueError('pending operand effect')
            internal.add(node)
            result = clone(node.args[1])
        else:
            internal.add(node)
            result = replace(node, args=tuple(clone(a) for a in node.args))
        memo[node] = result
        return result

    try:
        expression = clone(operand)
    except ValueError:
        return False
    supported = computed_int8_operand if operand.dtype.value == 'i8' else computed_half_operand
    views = {'after', 'cast', 'transpose', 'reshape', 'index', 'broadcast_to'}
    if not supported(expression, max_rank=len(operand.shape)) or not any(n.op not in views for n in internal):
        return False
    allowed = internal | {product}
    # A shared intermediate must retain its existing materialization. Also
    # reject the same expression packed into both operands of one product.
    if sum(arg is operand for arg in product.args) != 1:
        return False
    return all(node not in driver.packing_outputs
               and driver.packing_consumers.get(node, set()) <= allowed for node in internal)
