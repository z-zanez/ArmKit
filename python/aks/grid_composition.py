"""Pool-independent grid compilation and one flattened ready-graph launch."""

from dataclasses import dataclass

from .composition import _prepare_composition_buffers


@dataclass(frozen=True, eq=False)
class _BoundProgram:
    """Calls produced after composition root and private-storage validation."""

    calls: tuple
    owner: object

    def __iter__(self):
        return iter(self.calls)

    def __len__(self):
        return len(self.calls)

    def __getitem__(self, index):
        return self.calls[index]


@dataclass(frozen=True)
class GridComposition:
    plan: object
    children: tuple
    tuning_configuration: object = None
    _preparation: object = None

    @property
    def executable(self): return self

    @property
    def workspace_bytes(self):
        return self.plan.workspace_bytes if self._preparation is None else self._preparation.plan.workspace_bytes

    @property
    def execution_children(self):
        if self._preparation is None: return self.children
        selected = dict(self._preparation.stages)
        return tuple(selected.get(task.node, self.children[task.stage])
                     for task in self._preparation.plan.tasks)

    def execution_dependencies(self, calls=None):
        if self._preparation is not None: return self._preparation.plan.dependencies
        from .graph import plan_dependencies
        from .grid_tensor_plan import _dependencies
        return (_dependencies(self.plan, self.children) if calls is None else
                plan_dependencies(calls, dependencies=self.plan.dependencies))

    def prepare_program(self, inputs, outputs, workspace):
        if self._preparation is not None:
            return self._preparation.bind(self.children, inputs, outputs, workspace)
        arrays, destinations, scratch, _, _ = _prepare_composition_buffers(
            self.plan, inputs, outputs, workspace)
        return _BoundProgram(tuple(child.prepare(**values, outputs=out,
                     workspace=scratch[offset:offset + child.workspace_bytes])
                     for child, values, out, offset in zip(
                         self.children, arrays, destinations, self.plan.scratch_layout[0])), self)


def build_grid_composition(plan, compiler, *, tuning_configuration=None, _preparation=None):
    # Workers belong to the launch grid; compiling even an empty grid must not
    # create a pool, nor may a child kernel recursively dispatch to that pool.
    if any(stage.schedule.threads != 1 for stage in plan.stages):
        raise ValueError('grid composition requires serial stages')
    if (tuning_configuration is not None and tuning_configuration.partition is not None
            and tuning_configuration.partition.reuse_preparations and _preparation is None):
        raise ValueError('grid composition does not accept shared DAG preparation configurations')
    if _preparation is not None:
        from .grid_preparation import GridPreparationPlan
        if type(_preparation) is not GridPreparationPlan or _preparation.composition is not plan:
            raise ValueError('grid preparation belongs to a different composition')
    children = tuple(compiler.build(stage.kernel, schedule=stage.schedule,
                                   backend=plan.backend, target=plan.target) for stage in plan.stages)
    if any(child.kernel.digest != stage.kernel.digest or child.workspace_bytes != estimate.workspace_bytes
           for child, stage, estimate in zip(children, plan.stages, plan.estimate.members)):
        raise ValueError('grid stage compilation differs from inspection')
    if _preparation is not None:
        from .grid_preparation import build_grid_preparations
        _preparation = build_grid_preparations(_preparation, compiler)
    return GridComposition(plan, children, tuning_configuration, _preparation)


def prepare_grid_graph(pool, programs, dependencies, *, preparation_dependencies=None):
    """Keep local hazards after source ownership and private storage validation.

    The caller proves cross-program accesses on the original compiler IR and
    binds the same common roots plus disjoint output/workspace slices. Applying
    ordinary whole-view hazard analysis across programs would lose that proof
    and serialize disjoint indexed updates. Analyze each program, then union
    the local DAGs without introducing cross-program barriers.
    """
    from .graph import plan_dependencies, _dependency_plan
    from .pool import PreparedReadyGraph
    calls, edges = [], {}
    for program in programs:
        local = (plan_dependencies(program, dependencies=dependencies)
                 if preparation_dependencies is None else preparation_dependencies)
        offset = len(calls)
        edges.update(((edge.source + offset, edge.target + offset), edge.reasons) for edge in local.edges)
        calls.extend(program)
    graph = PreparedReadyGraph.__new__(PreparedReadyGraph)
    graph._original_calls = tuple(calls)
    graph._dependency_plan = _dependency_plan(len(calls), edges)
    graph._initialize_graph(pool, buffer_checks='python', dispatch='ctypes')
    return graph
