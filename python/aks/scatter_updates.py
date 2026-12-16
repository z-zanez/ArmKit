"""Donate private loop states to terminal indexed updates after old reads finish."""
from functools import wraps


_MATERIALIZED = frozenset({'matmul', 'batched_matmul', 'sum', 'max', 'min'})


def unview(node):
    while node.op in {'reshape', 'after'}:
        node = node.args[-1]
    return node


def inplace_states(region, leaders, moving, *, snapshots=()):
    if any(n.op in {'memory_write', 'assertion', 'while_result', 'conditional_result'}
           or n.op.startswith('atomic_') for n in region.semantic_nodes):
        return frozenset()
    positions = {node: i for i, node in enumerate(region.nodes)}
    selected = []
    for state in moving:
        output = region.outputs[state]
        update = unview(output)
        if update.op != 'scatter' or output.dtype.value not in {'f32', 'f64', 'i32'}:
            continue
        parameter = unview(update.args[0])
        if (parameter.op != 'input' or not parameter.attr('name').startswith('state_')
                or leaders[int(parameter.attr('name')[6:])] != state):
            continue
        boundary, known = positions[update], {}

        def ready(node):
            if node not in known:
                if node.op == 'input' and node.attr('name').startswith('state_'):
                    result = leaders[int(node.attr('name')[6:])] != state
                elif (node.op in _MATERIALIZED or node in snapshots) and positions[node] < boundary:
                    result = True
                else:
                    args = node.args[1:] if node is update else node.args
                    result = all(ready(a) for a in args)
                known[node] = result
            return known[node]

        if all(ready(root) for root in region.outputs):
            selected.append(state)
    return frozenset(selected)


def track_destinations(method):
    @wraps(method)
    def tracked(self, nodes, **kwargs):
        nodes = tuple(nodes)
        previous = getattr(self, '_scatter_update_context', None)
        previous_chains = getattr(self, '_scatter_chain_candidates', ())
        destinations = {unview(output): (output, state)
            for output, state in dict(kwargs.get('inplace_destinations', ())).items()
            if unview(output).op == 'scatter'}
        outputs = tuple(kwargs.get('outputs', ()))
        effects = tuple(n for n in nodes
            if n.op.startswith('memory_') or n.op in {
                'assertion', 'loop_result', 'while_result', 'conditional_result'})
        self._scatter_update_context = destinations, outputs, effects, set()
        self._scatter_chain_candidates = chain_candidates(nodes, outputs)
        try:
            return method(self, nodes, **kwargs)
        finally:
            self._scatter_update_context = previous
            self._scatter_chain_candidates = previous_chains
    return tracked


def track_loop_completion(method):
    @wraps(method)
    def tracked(self, node):
        result = method(self, node)
        context = getattr(self, '_scatter_update_context', None)
        if context is not None:
            from .control_flow import loop_key
            context[3].add(loop_key(node))
        return result
    return tracked


def donate(lowerer, node):
    context = getattr(lowerer, '_scatter_update_context', None)
    if context is None or node not in context[0]:
        return donate_chain(lowerer, node)
    output, state = context[0][node]
    storage = lowerer.materialized[state]
    if lowerer.materialized.get(unview(node.args[0])) != storage:
        return None
    known = {}

    def completed_storage(value):
        from .control_flow import loop_key
        if value.op != 'loop_result' or loop_key(value) not in context[3]:
            return None
        slots = lowerer.loop_states[loop_key(value)]
        slot = slots[value.attr('output_index')]
        return lowerer.materialized.get(slot)

    def ready(value):
        if value not in known:
            if value is node:
                result = all(ready(a) for a in value.args[1:])
            elif value in lowerer.materialized:
                result = lowerer.materialized[value] != storage
            elif (finished := completed_storage(value)) is not None:
                # A sibling result may not have its lazy alias installed yet.
                # Read the completed loop's actual result slot, not its inputs.
                result = finished != storage
            else:
                result = all(ready(a) for a in value.args)
            known[value] = result
        return known[value]

    # Recheck actual materializations after scheduling; source order alone is
    # insufficient when another result still needs the previous state.
    if not all(ready(root) for root in context[1]):
        return None
    base = unview(node.args[0])
    if not all((root is base and completed_storage(root) == storage)
               or ready(root) for root in context[2]):
        return None
    lowerer.materialized[node] = lowerer.materialized[output] = storage
    return storage[0]


def chain_candidates(nodes, outputs):
    """A private scatter result with one consumer has no observable snapshot."""
    users = {}
    local = set(nodes)
    observed = set(outputs)
    for node in nodes:
        for arg in node.args:
            users.setdefault(arg, set()).add(node)
    candidates = []
    for node in nodes:
        if node.op != 'scatter' or node.dtype.value != 'f32':
            continue
        base = node.args[0]
        if (base.op != 'scatter' or base not in local or base in observed
                or users.get(base) != {node} or base in node.args[1:]
                or base.type != node.type):
            continue
        candidates.append(node)
    return frozenset(candidates)


def donate_chain(lowerer, node):
    if node not in getattr(lowerer, '_scatter_chain_candidates', ()):
        return None
    storage = lowerer.materialized.get(node.args[0])
    if storage is None or storage[0] in lowerer.workspace_rotations:
        return None
    lowerer.materialized[node] = storage
    return storage[0]
