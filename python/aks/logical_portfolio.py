"""Bounded graph-cost diversity for measured search, never a latency oracle.

Keep the leading shape candidates, then cover nondominated preparation,
ZA/vector work and storage tradeoffs. Counts refer to lowered operations and
their proven upper bounds, not machine instructions, bytes transferred or
cycles. Unknown bounds are not treated as zero or evidence of dominance.
"""
import math


def _sum(operations,predicate):
    if operations is None:return None
    values=[v['upper'] for name,v in operations.items() if predicate(name)]
    return None if any(v is None for v in values) else sum(values)


def costs(plan):
    classification=plan.get('work_classification')
    if classification not in (None,'arm-lowered-v2'):
        raise ValueError('unsupported logical work classification')
    if classification is None:
        # Reconstruct historical portfolios with their original (including
        # misclassified mixed-precision) costs, never silently reinterpret them.
        matrix=lambda n:n in ('arm_mopa','arm_bfmopa','arm_smopa','arm_umopa')
        exports=lambda n:n.startswith('arm_za_') and ('read' in n or 'store' in n)
        vector=lambda n:(n.startswith('arm_') and not n.startswith('arm_za_') and not matrix(n)
                         and not any(s in n for s in ('load','store','predicate','stream')))
        memory=lambda n:any(s in n for s in ('load','store','read','write'))
    else:
        from .arm_work import MATRIX_OPS,za_export,vector_operation,memory_operation
        matrix=MATRIX_OPS.__contains__
        exports,vector,memory=za_export,vector_operation,memory_operation
    work=plan['lowered_work']
    if work.get('frontier') not in (None,'emission-ir-v1'):
        raise ValueError('unsupported logical work frontier')
    if work.get('frontier') is not None and work.get('backend') not in ('c','llvm'):
        raise ValueError('unsupported logical work backend')
    operations=work['operations']
    # Counts already include the complete grid. Retain unavailable compute
    # occupancy as a separate cost: preparation can have another parallelism.
    occupied=min(plan['workers'],plan['compute_tasks'])
    prepare=[stage for stage in work['stages'] if stage['role']=='prepare']
    prepared=[_sum(stage['operations'],lambda _:True) for stage in prepare]
    result = dict(
        matrix_work=_sum(operations,matrix),
        za_exports=_sum(operations,exports),
        vector_work=_sum(operations,vector),
        memory_operations=_sum(operations,memory),
        preparation_work=None if any(v is None for v in prepared) else sum(prepared),
        programs=plan['compute_tasks'],
        source_bytes=plan['numerical_source_bytes'],
        workspace_bytes=plan['memory']['workspace_bytes'],
        idle_workers=plan['workers']-occupied)
    from .emission_pressure import validated_grid_pressure
    pressure = validated_grid_pressure(work)
    if pressure is not None:
        peaks = pressure['peaks']
        for output, bank in (('integer_live_values', 'integer_values'),
                             ('simd_live_values', 'simd_values'),
                             ('predicate_live_values', 'predicate_values')):
            result[output] = None if peaks is None else peaks[bank]
    from .preparation_work import validate as preparation_cost
    attributed = preparation_cost(work)
    if attributed is not None:
        result.update(attributed)
    from .typed_execution_work import validate as typed_cost
    typed = typed_cost(work)
    if typed is not None:
        result.update(typed)
    return result


def _vector(row):
    return tuple(costs(row['plan']).values())


def _dominates(left,right):
    return (all(a is not None and b is not None and a<=b for a,b in zip(left,right))
            and any(a<b for a,b in zip(left,right)))


def _distance(left,right):
    # Log distance gives proportional changes comparable weight. No fitted
    # throughput constant, source name or exact tensor dimension participates.
    known=[abs(math.log2(1+a)-math.log2(1+b)) for a,b in zip(left,right)
           if a is not None and b is not None]
    return sum(known)/len(known) if known else 0.


def select(rows,limit):
    """Keep leading heuristic anchors, then diversify finite Pareto cost layers.

    Unsupported candidates remain in diagnostics, not the measured portfolio.
    Missing analysis falls back to shape rank. The first eligible candidate is
    never displaced, including when the caller allows only one measurement.
    """
    eligible=[i for i,row in enumerate(rows) if row['status']=='inspected']
    contracts={(rows[i]['plan'].get('work_classification'),
                rows[i]['plan']['lowered_work'].get('frontier'),
                rows[i]['plan']['lowered_work'].get('backend'),
                'register_pressure' in rows[i]['plan']['lowered_work'],
                'operand_preparation' in rows[i]['plan']['lowered_work'],
                'typed_execution' in rows[i]['plan']['lowered_work']) for i in eligible}
    if len(contracts)>1:
        raise ValueError('logical portfolio mixes work frontiers, backends, register pressure or preparation contracts')
    if len(eligible)<=limit:return eligible
    vectors={i:_vector(rows[i]) for i in eligible}
    selected=eligible[:min(limit,max(2,limit//2))]
    pending=[i for i in eligible if i not in selected]
    while pending and len(selected)<limit:
        complete=[i for i in pending if all(v is not None for v in vectors[i])]
        frontier=[i for i in complete if not any(_dominates(vectors[j],vectors[i])
                                                 for j in eligible if j!=i)]
        # A baseline may dominate every remaining plan. Keep useful alternatives
        # from the next finite layer; do not pretend unknown work is cheaper.
        if not frontier:
            frontier=[i for i in complete if not any(_dominates(vectors[j],vectors[i])
                                                     for j in complete if j!=i)]
        if not frontier:frontier=pending[:1]
        chosen=max(frontier,key=lambda i:(min(_distance(vectors[i],vectors[j]) for j in selected),-i))
        selected.append(chosen);pending.remove(chosen)
    return selected
