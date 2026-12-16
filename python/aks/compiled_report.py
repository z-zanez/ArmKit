"""Read selected execution contracts without rerunning compiler decisions."""

from copy import deepcopy


def _children(executables):
    identifiers, records, indices = {}, [], []
    for executable in executables:
        key = id(executable)
        if key not in identifiers:
            identifiers[key] = len(records)
            records.append(_execution(executable))
        indices.append(identifiers[key])
    return dict(children=records, child_indices=indices)


def _execution(executable):
    from .choice_artifact import ChoiceArtifact
    from .plan_choice import ChoiceExecutable
    from .parallel import ParallelArtifact, ParallelExecutable
    from .composition import CompiledComposition
    from .source_artifact import CompositionArtifact
    from .function_bundle import _ProgramExecutable

    if isinstance(executable, _ProgramExecutable):
        return dict(kind='program', workspace_bytes=executable.workspace_bytes,
                    program=executable.data)
    if isinstance(executable, (ChoiceArtifact, ChoiceExecutable)):
        return dict(kind='choice', workspace_bytes=executable.workspace_bytes,
                    selector=executable.selector.to_dict(), fallback=executable.selector.fallback,
                    branches=[_execution(branch) for branch in executable.branches])
    if isinstance(executable, (ParallelArtifact, ParallelExecutable)):
        result = dict(kind='parallel', schedule=executable.schedule.to_dict(),
                      partition=executable.plan.to_dict(),
                      workspace_bytes=executable.workspace_bytes,
                      workspace_offsets=list(executable.workspace_offsets),
                      **_children(executable.children))
        if executable._shared is not None:
            stages, producers = executable._shared
            result['shared_preparation'] = stages.plan.to_dict()
            result['producers'] = _children(producers)
        return result
    if isinstance(executable, (CompiledComposition, CompositionArtifact)):
        from .composition_storage import stage_dependencies
        plan = executable.plan
        dependencies = stage_dependencies(plan)
        children = (executable.executable.children if isinstance(executable, CompiledComposition)
                    else executable.children)
        intermediate_offsets, intermediate_bytes = plan.intermediate_layout
        scratch_offsets, scratch_bytes = plan.scratch_layout
        result = dict(kind='composition', target=plan.target.to_dict(), backend=plan.backend,
                      workers=plan.estimate.workers, workspace_bytes=executable.workspace_bytes,
                      dependencies=[[edge.source, edge.target] for edge in dependencies.edges],
                      dependency_stages=[list(stage) for stage in dependencies.stages],
                      stage_bindings=[dict(inputs=list(stage.inputs), outputs=list(stage.outputs))
                                      for stage in plan.stages],
                      intermediates=list(zip(plan.intermediate_ids, intermediate_offsets)),
                      intermediate_bytes=intermediate_bytes, scratch_offsets=list(scratch_offsets),
                      scratch_bytes=scratch_bytes, **_children(children))
        if executable._preparation is not None:
            preparation = executable._preparation
            result['shared_preparation'] = dict(
                workspace_bytes=preparation.workspace_bytes,
                layout=preparation.preflight.to_dict(),
                stages=[dict(node=node, task=task, execution=_execution(binary))
                        for node, task, binary in preparation.stages])
        return result
    metadata = executable.metadata['metadata']
    fields = ('abi', 'backend', 'schedule', 'source_sha256', 'toolchain', 'flags',
              'block_plan', 'region_plan', 'workspace_plan', 'workspace_demand',
              'execution_resources', 'preparation_stage')
    return dict(kind='kernel', workspace_bytes=executable.workspace_bytes,
                target_requirements=metadata.get('target'),
                **{key: metadata[key] for key in fields if key in metadata})


def describe(handle):
    result = _execution(handle.executable)
    result.update(format='aks-compiled-report', version=1, measured=False,
                  backend=handle.backend,
                  input_names=[node.attr('name') for node in handle.kernel.inputs],
                  output_schema=handle.output_schema)
    return deepcopy(result)
