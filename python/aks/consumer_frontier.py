"""Closed column-consumer frontiers, independent of their storage lowering.

This proves which reductions and matrix operands consume a complete FP32
producer. It does not prove that matrix partial sums can remain in ZA, erase
rounding, or choose between a snapshot and a register stream. Those decisions
must respect the recorded conversion and effect boundaries and target budgets.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class MatrixUse:
    operand: object
    product: object
    axis: int


@dataclass(frozen=True)
class ConsumerFrontier:
    producer: object
    reductions: tuple
    matrix_uses: tuple
    conversions: frozenset
    completed_effects: frozenset


def column_frontier(producer, reductions, *, users, outputs, once, completed,
                    operand_dtypes=('f32',), allow_conversion=False, prepared=()):
    """Prove every producer/view use ends in the specified consumer set.

    Transposition tracks the independent column axis through typed views.
    Only one FP32-to-operand conversion per path is accepted; distinct casts
    remain distinct boundaries. Effects are crossed only with a caller proof
    of completion. Any public escape, unsupported consumer, prepared operand
    or incompatible orientation rejects the entire frontier.
    """
    if producer.dtype.value != 'f32' or len(producer.shape) != 2:
        return None
    reductions=tuple(reductions)
    if not reductions or any(n.op not in {'sum','min','max'} or n.dtype.value!='f32'
                             or n.attr('axis')!=0 for n in reductions):
        return None
    effects=set()
    for reduction in reductions:
        node=reduction.args[0]
        while node.op=='after' and completed(node.args[0]):
            effects.add(node.args[0]); node=node.args[1]
        if node is not producer: return None
    pending,seen,conversions,found=[(producer,False)],set(),set(),[]
    while pending:
        value,transposed=pending.pop()
        if (value,transposed) in seen: continue
        seen.add((value,transposed))
        if value in outputs or value in prepared or not users.get(value): return None
        for user in users[value]:
            if user in reductions and value.dtype.value=='f32' and not transposed:
                continue
            if user.op=='after' and user.args[1] is value and completed(user.args[0]):
                effects.add(user.args[0]); pending.append((user,transposed))
            elif (allow_conversion and user.op=='cast' and value.dtype.value=='f32'
                  and user.dtype.value in operand_dtypes and user.dtype.value!='f32'):
                conversions.add(user); pending.append((user,transposed))
            elif user.op=='transpose' and user.attr('axes')==(1,0):
                pending.append((user,not transposed))
            elif (user.op=='matmul' and value.dtype.value in operand_dtypes
                  and (user.args[0] is value)!=(user.args[1] is value)):
                axis=0 if user.args[0] is value else 1
                if transposed!=(axis==0) or value in once or value in prepared:
                    return None
                found.append(MatrixUse(value,user,axis))
            else:
                return None
    if not found: return None
    return ConsumerFrontier(producer,reductions,tuple(dict.fromkeys(found)),
                            frozenset(conversions),frozenset(effects))
