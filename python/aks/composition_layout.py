"""Compiler-owned internal layouts; public tensors keep their original ABI."""

from dataclasses import replace


def _layout_stages(kernel, stages, column_major):
    if not column_major:
        return stages
    roots = set(kernel.outputs)
    producers = {i: stage for stage in stages for i in stage.outputs}
    for i in column_major:
        if i not in producers or kernel.nodes[i] in roots:
            raise ValueError('column_major must identify private intermediate tensors')
        node = kernel.nodes[i]
        if (len(node.shape) != 2 or min(node.shape) <= 1
                or node.dtype.value not in {'f32', 'f16', 'bf16', 'i32', 'i8', 'u8', 'bool'}):
            raise ValueError('column_major requires supported nondegenerate rank-two intermediates')
        if any(kernel.nodes[j] in roots for j in producers[i].outputs):
            raise ValueError('column_major producer must not also publish public outputs')
    chosen = set(column_major)
    return tuple(replace(stage, schedule=replace(stage.schedule, output_layout='strided'))
                 if chosen.intersection(stage.outputs) else stage for stage in stages)


def _source_axis(node, axis):
    """Resolve the exact unit-stride requirement through operand views."""
    from .access_analysis import AccessAnalysis
    view = AccessAnalysis().view(node)
    if view is None or view.axes[axis].constant:
        return None
    fact = view.axes[axis]
    return view.leaf.attr('name'), fact.input_axis, fact.multiplier


def _column_major_candidates(plan, *, compiler=None):
    """Propose one bounded layout alternative using actual lowering conditions."""
    from .composition_preparation import _lower_composition_programs
    private = set(plan.intermediate_ids)
    if not private:
        return ()
    chosen = set()
    for index, program in _lower_composition_programs(plan, compiler=compiler).items():
        bindings = dict(plan.stages[index].inputs)
        for region in program.preparations:
            layout = dict(region.layout)
            if (layout.get('kind') != 'vector-view' or not layout.get('conditional')
                    or layout.get('storage') not in {'f32', 'f16', 'bf16', 'i32', 'i8', 'u8', 'bool'}
                    or layout.get('axis', -1) < 0):
                continue
            source = _source_axis(region.operand, layout['axis'])
            if source is None:
                continue
            name, axis, step = source
            node_id = bindings[name]
            if node_id not in private or axis != 0 or step != 1:
                continue
            try:
                _layout_stages(plan.kernel, plan.stages, (node_id,))
            except ValueError:
                continue
            chosen.add(node_id)
    return tuple(sorted(chosen))


def _column_export_candidates(plan, inputs=None, outputs=None, *, rejections=None, compiler=None,
                              alternatives=False):
    """Resolve column proposals in producer order using known input strides."""
    from .arm import lower_sme, lower_sve
    from .compilation_reuse import arm_program
    from .sme_column_output import column_epilogue_views
    from .sve_column_pointwise import column_pointwise_views
    from .pointwise_traversal import column_requirements
    from .sve_reduction import _OUTPUT_STORES
    if inputs is not None:
        plan.kernel.input_bindings(inputs)
    roots = {}
    if outputs is not None:
        outputs = tuple(outputs)
        if len(outputs) != len(plan.output_ids):
            raise ValueError('composition output count differs')
        roots = dict(zip(plan.output_ids, outputs))
    candidates = set(_column_major_candidates(plan, compiler=compiler))
    if not candidates:
        return ()
    inspected, coupled = {}, {}

    def has_export(body):
        return any(ins.op == 'arm_za_read_vertical_f32'
                   or (ins.op in _OUTPUT_STORES.values() and ins.attrs.get('vector_axis') == 0)
                   or has_export(ins.body) for ins in body)

    def input_requirements(index):
        if index in inspected:
            return inspected[index]
        stage = plan.stages[index]
        views, requirements = None, None
        if stage.schedule.matrix_engine in {'sme', 'sve'}:
            engine = stage.schedule.matrix_engine
            lower = lower_sme if engine == 'sme' else lower_sve
            setting = replace(stage.schedule, output_layout='strided')
            program = (lower(stage.kernel, setting, plan.target) if compiler is None else
                       arm_program(compiler, stage.kernel, plan.backend, setting, plan.target))
            if has_export(program.body):
                if engine == 'sme':
                    dot = next(node for node in program.kernel.nodes if node.op == 'matmul')
                    views = column_epilogue_views(program.kernel.outputs[0], dot)
                else:
                    views = column_pointwise_views(program.kernel, program.schedule)
                    if views is None:
                        facts = column_requirements(program.kernel, program.schedule)
                        if facts is not None:
                            requirements = tuple((leaf.attr('name'), axis, expected)
                                                 for leaf, axis, expected in facts[1])
        if views is not None:
            requirements = []
            for view in views:
                if len(view.shape) != 2 or view.shape[0] <= 1:
                    continue
                source = _source_axis(view, 0)
                if source is None:
                    requirements = None
                    break
                requirements.append(source)
            if requirements is not None:
                requirements = tuple(dict.fromkeys(requirements))
        if (requirements is not None and stage.schedule.matrix_engine == 'sve'
                and len(stage.outputs) > 1 and set(stage.outputs) <= set(plan.intermediate_ids)):
            coupled[index] = set(stage.outputs)
        inspected[index] = requirements
        return requirements

    def select(proposals, rejected):
        chosen, values = set(), {i: None if inputs is None else inputs[node.attr('name')]
            for i, node in enumerate(plan.kernel.nodes) if node.op in {'input', 'buffer_input'}}
        for index, stage in enumerate(plan.stages):
            proposed = proposals.intersection(stage.outputs)
            if proposed:
                requirements = input_requirements(index)
                proposed = coupled.get(index, proposed)
                bindings, compatible = dict(stage.inputs), requirements is not None
                for name, axis, step in requirements or ():
                    value = values[bindings[name]]
                    # Symbolic discovery retains guarded alternatives when an
                    # external view is unknown; bound discovery proves the guard.
                    if value is not None and value.strides[axis] * step != value.itemsize:
                        compatible = False
                        if rejected is not None:
                            rejected.append(dict(stage=index, outputs=sorted(proposed),
                                reason='epilogue-row-stride' if stage.schedule.matrix_engine == 'sme' else 'pointwise-row-stride',
                                input=name, source_node=bindings[name],
                                stride_bytes=value.strides[axis]*step, required_bytes=value.itemsize))
                        break
                if compatible:
                    chosen.update(proposed)
            # Later epilogues see only layouts actually retained for their producers.
            layout_plan = replace(plan, column_major=tuple(sorted(chosen)))
            values.update({i: roots[i] if i in roots else layout_plan.intermediate_view(i, 0)
                           for i in stage.outputs})
        return chosen

    original = select(candidates, rejections)
    ordinary = tuple(sorted(original))
    if not alternatives:
        return ordinary
    result = (ordinary,) if ordinary else ()
    def finish(choices):
        from .layout_cost import layout_tradeoffs
        return layout_tradeoffs(plan, choices, inputs, outputs, compiler=compiler)

    if candidates <= original:
        return finish(result)

    # Propagate column guards backwards through private producers, then prove
    # them forwards against the layouts actually retained at each stage.
    expanded, requirements = set(candidates), {}
    private = set(plan.intermediate_ids)
    for index in range(len(plan.stages)-1, -1, -1):
        stage = plan.stages[index]
        proposed = expanded.intersection(stage.outputs)
        if not proposed:
            continue
        bindings = dict(stage.inputs)
        stage_requirements = input_requirements(index)
        proposed = coupled.get(index, proposed)
        expanded.update(proposed)
        for name, axis, step in stage_requirements or ():
            node = bindings[name]
            if node not in private or axis != 0 or step != 1:
                continue
            try:
                _layout_stages(plan.kernel, plan.stages, (node,))
            except ValueError:
                continue
            expanded.add(node)
            for output in proposed:
                requirements.setdefault(output, set()).add(node)
    if expanded == candidates:
        return finish(result)
    selected = select(expanded, None)
    retained = selected & candidates
    if not retained - original:
        return finish(result)
    peers = {node: group for group in coupled.values() for node in group}
    pending = list(retained)
    while pending:
        current = pending.pop()
        needed = set(requirements.get(current, ())) | peers.get(current, set())
        for node in needed:
            if node in selected and node not in retained:
                retained.add(node)
                pending.append(node)
    return finish((*result, tuple(sorted(retained))))
