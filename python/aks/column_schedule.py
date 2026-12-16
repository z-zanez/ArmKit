"""Find closed pointwise producer uses before their matrix operand is prepared."""
from .consumer_frontier import column_frontier


MAPS = frozenset({'add', 'sub', 'mul', 'abs'})

def preferred(groups, materialized, once, users, outputs, completed):
    position = {node: index for index, group in enumerate(groups) for node in group}
    selected = []
    for group in groups:
        if len(group) != 1:
            continue
        reduction = group[0]
        if reduction.op != 'sum' or reduction.dtype.value != 'f32' or reduction.attr('axis') != 0 or reduction in once:
            continue
        producer = reduction.args[0]
        while producer.op == 'after':
            producer = producer.args[1]
        if producer.op not in MAPS or producer in materialized or producer in once:
            continue
        def ready_at(token, index):
            where = position.get(token)
            return (where is not None and where < index) or completed(token)
        use = column_frontier(producer,group,users=users,outputs=outputs,once=once,
            completed=lambda token: ready_at(token,position[reduction]),prepared=materialized)
        if use is None or len(use.matrix_uses) != 1:
            continue
        consumer, = use.matrix_uses
        if consumer.axis != 0 or consumer.product not in position:
            continue
        index = position[consumer.product]
        if index >= position[reduction] or not all(ready_at(t,index) for t in use.completed_effects):
            continue
        if not all(ready_at(t,index) for t in _effect_dependencies(producer,materialized)):
            continue
        selected.append(producer)
    return tuple(dict.fromkeys(selected))

def _effect_dependencies(producer, materialized):
    pending, seen = [producer], set()
    while pending:
        node = pending.pop()
        if node in seen or node in materialized:
            continue
        seen.add(node)
        if node.op == 'after':
            yield node.args[0]
            pending.append(node.args[1])
        elif node.op in {'input','buffer_input','constant','constant_table','arange'}:
            continue
        elif node.op.startswith('memory_') or node.op in {'assertion','loop_result','conditional_result','while_result'}:
            yield node
        else:
            pending.extend(node.args)
