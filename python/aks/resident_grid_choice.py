"""Aggregation choice using lowered private-ZA residency work.

This is a bounded structural filter, not a calibrated latency predictor.
"""
from types import SimpleNamespace


def select(kernel, grid, preceding, compiler, target, backend, *, workers,
           cache_bytes, policy=None, allow_host_queries=False, enabled=None,
           diagnostics=None, planning_budget=None, storage=None):
    if enabled is None:
        enabled = (backend in ('c', 'llvm') and getattr(target, 'sve_bits', None) == 512
                   and getattr(target, 'sme_bits', None) == 512)
    if (not enabled or not cache_bytes or workers < 1
            or (policy is not None and policy.reuse != 'auto')):
        return preceding
    from .grid_shared_packing import plan
    from .shared_product_reuse import may_retain
    reads = plan(kernel, grid, floating=True)
    if not any(not read.iteration for read in reads) or not may_retain(kernel, reads):
        return preceding
    from .arm_work import MATRIX_OPS, ZA_READS
    from .block_resources import working_set_fits
    from .compiler_pipeline import plan_source
    from .grid_grouping import ProgramGrouping, candidate_widths, group_programs, read_bytes
    from .grid_shared_compile import plan_shared_grid
    from .lowered_work import grid_work
    from .grid_budget import GridStorage, estimate_grid, estimate_shared_grid
    from .grid_shared_artifact import SharedPackingArtifact
    storage = GridStorage(True, workers, True) if storage is None else storage
    if not isinstance(storage, GridStorage) or storage.workers != workers:
        raise ValueError('grouping storage differs from execution workers')
    limit = 512 << 20 if planning_budget is None else min(512 << 20, planning_budget.total_bytes)

    def evaluate(choice):
        graph, physical, columns, resident_products = choice
        schedule, composition = plan_source(graph, compiler, target, backend, None,
            task_grid=True, policy=policy, column_exports=columns,
            allow_host_queries=allow_host_queries)
        if composition is not None or schedule.matrix_engine != 'sme':
            return None
        estimate = compiler.inspect(graph, backend=backend, schedule=schedule, target=target)
        preview = SimpleNamespace(core=SimpleNamespace(workspace_bytes=estimate.workspace_bytes, stage_count=1),
            kernel=graph, grid=physical, function=None, _workers=workers, _shared=None)
        shared = plan_shared_grid(graph, schedule, target, physical, workers=workers,
            private_cache_bytes=cache_bytes, workspace_limit=limit, owner_local=True,
            _resident_products=resident_products, planning_budget=planning_budget,
            memory_estimate=lambda plan: estimate_shared_grid(preview, plan, storage=storage))
        if shared is not None:
            preview._shared = SharedPackingArtifact(shared, (), target)
            private = shared.private_stride
        else:
            private = (estimate.workspace_bytes + 63) // 64 * 64
        memory = estimate_grid(preview, storage=storage)
        rejection = (planning_budget.rejection(memory, total_limit=limit) if planning_budget is not None
                     else 'whole-launch memory budget' if memory.total_bytes > limit else None)
        if not working_set_fits(private, read_bytes(graph), cache_bytes):
            return None
        work = grid_work(compiler, graph, schedule, None, shared, target, backend, physical)
        operations = work['operations']
        if operations is None:
            return None

        def bounds(names):
            selected = [v for name, v in operations.items() if name in names]
            if any(v['upper'] is None for v in selected):
                return None
            return sum(v['lower'] for v in selected), sum(v['upper'] for v in selected)

        matrix = bounds(MATRIX_OPS)
        rows = bounds(ZA_READS | {'arm_za_write', 'arm_za_write_i32'})
        if matrix is None or rows is None:
            return None
        return dict(grid=list(physical), matrix=matrix, za_rows=rows, workspace=memory.workspace_bytes,
                    total_bytes=memory.total_bytes, budget_rejection=rejection,
                    retained=shared is not None and shared.resident_products)

    try:
        original = evaluate(preceding)
    except (ValueError, NotImplementedError):
        return preceding
    if original is None:
        return preceding
    if diagnostics is not None:
        diagnostics.append(dict(role='preceding', **original))
    # The existing legal grouping widths already enforce bounded expansion and
    # scheduling waves. Prefer fewer tasks among plans that keep the benefit.
    choices = []
    for width in candidate_widths(grid, workers):
        try:
            grouped = group_programs(kernel, grid, width)
        except (ValueError, NotImplementedError):
            continue
        if grouped is not None:
            choices.append(ProgramGrouping(*grouped[:2], False, True))
    choices.append(ProgramGrouping(kernel, grid, False, True))
    seen = {(preceding.kernel.digest, tuple(preceding.grid), preceding.column_exports,
             preceding.resident_products)}
    for choice in choices:
        identity = choice.kernel.digest, tuple(choice.grid), choice.column_exports, choice.resident_products
        if identity in seen:
            continue
        seen.add(identity)
        try:
            candidate = evaluate(choice)
        except (ValueError, NotImplementedError):
            continue
        if candidate is None:
            continue
        saved = original['matrix'][0] - candidate['matrix'][1]
        # Row moves serialize ZA access. Require a work margin over the entire
        # candidate's row-transfer count, not just fewer outer products.
        accepted = (candidate['retained'] and candidate['budget_rejection'] is None and saved > 0
                    and 2 * saved > 3 * candidate['za_rows'][1]
                    and candidate['workspace'] <= original['workspace'])
        if diagnostics is not None:
            diagnostics.append(dict(role='candidate', selected=accepted, saved_matrix_lower=saved,
                                    **candidate))
        if accepted:
            return choice
    return preceding
