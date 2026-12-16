"""Scratch-free SVE evaluation of translated input neighborhoods."""
from .access_analysis import AccessAnalysis
from .lowering import Instruction
from .sve_reduction import SVEReductionLowerer


def eligible(kernel, schedule):
    if (schedule.matrix_engine != 'sve' or schedule.vector_loop != 'masked'
            or schedule.math_mode != 'strict' or schedule.regions
            or not any(n.shape for n in kernel.outputs)):
        return False
    from .transforms import common_subexpressions
    kernel = common_subexpressions(kernel)
    if any(type(size) is not int for node in kernel.nodes for size in node.shape):
        return False
    allowed = {'input', 'index', 'transpose', 'constant', 'add', 'sub', 'mul', 'fma', 'cast',
               'bitcast', 'div', 'sqrt', 'abs', 'minimum', 'maximum', 'select', 'lt', 'le', 'gt', 'ge',
               'eq', 'ne', 'reshape', 'broadcast_to', 'arange',
               'logical_and', 'logical_or', 'logical_xor', 'logical_not',
               'exp', 'log', 'tanh', 'pow'}
    from .sve_producer_reduction import plan
    producer = plan(kernel)
    if producer is not None:
        allowed |= {'sum', 'min', 'max'}
    if any(n.op not in allowed or n.dtype.value not in
           {'f32', 'f16', 'bf16', 'i8', 'u8', 'i32', 'bool'} for n in kernel.nodes):
        return False
    if any(n.op == 'input' and n.dtype.value == 'bool' for n in kernel.nodes):
        return False
    analysis = AccessAnalysis()
    read_outputs = producer.reads if producer is not None else kernel.outputs
    reads = [analysis.reads(output) for output in read_outputs]
    if any(items is None for items in reads):
        return False
    if producer is not None:
        return True
    # A standalone widening conversion consumes every source element once.
    # Loading through the affine view avoids packing an additional FP32 copy.
    if all(output.op == 'cast' and output.dtype.value == 'f32'
           and output.args[0].dtype.value in {'bf16', 'f16'}
           and analysis.view(output.args[0]) is not None for output in kernel.outputs):
        return True
    # Output groups independently bound fusion and retained registers; the total
    # number of results does not require input packing.
    # Transcendental expressions share the proven input geometry of neighborhoods;
    # transcendental arithmetic alone does not require operand packing.
    if any(node.op in {'pow', 'exp', 'log', 'tanh'} for node in kernel.nodes):
        return True
    from .select_math import branch_plans
    if branch_plans(kernel):
        return True
    # A shared source at distinct offsets proves a neighborhood rather than a
    # generic pointwise program whose existing schedule may already be tuned.
    origins = {}
    for output, items in zip(kernel.outputs, reads):
        for read in items:
            if read.node.shape != output.shape:
                continue
            key = read.view.leaf, read.view.axes
            origins.setdefault(key, set()).add(read.view.origin)
    return any(len(offsets) > 1 for offsets in origins.values())


class AffineReadLowerer(SVEReductionLowerer):
    def output(self, node, output_id, *, outputs=None):
        from .sve_broadcast_reuse import output as broadcast_output
        retained = broadcast_output(self, ((output_id, node),) if outputs is None else outputs)
        if retained is not None:
            return retained
        from .neighborhood_reuse import output, row_reuse
        views = row_reuse(self.kernel, self.schedule.tile[0]) if self.contiguous_reads else None
        if views is not None:
            return output(self, node, output_id, views)
        from .sve_coordinate_loops import output as coordinate_output
        coordinates = coordinate_output(self, node, output_id, outputs=outputs)
        if coordinates is not None:
            return coordinates
        return super().output(node, output_id, outputs=outputs)

    def load_view(self, node, indices, varying_axis, predicate, body, *, direct_access=None):
        key = getattr(self, 'domain_reads', {}).get(node)
        if key is not None:
            self.read_axes.add((node, varying_axis))
            if key in self.domain_values:
                return self.domain_values[key]
        value = self.affine_load(node, indices, varying_axis, predicate, body,
                                 direct_access=direct_access)
        if key is not None:
            self.domain_values[key] = value
        return value

    def affine_load(self, node, indices, varying_axis, predicate, body, *, direct_access=None):
        if varying_axis < 0 or node.shape[varying_axis] == 1:
            return super().load_view(node, indices, varying_axis, predicate, body,
                                     direct_access=True)
        self.read_axes.add((node, varying_axis))
        if not self.contiguous_reads:
            self.direct_read_views = {node}
            return super().load_view(node, indices, varying_axis, predicate, body)
        view = getattr(self, 'reuse_views', {}).get(node)
        key = None
        if view is not None:
            origin = list(view.origin)
            origin[-2] += self.reuse_row
            key = view.leaf, tuple(origin)
            if key in self.reused_reads:
                return self.reused_reads[key]
        source_offset = self.view_offset(node, indices, body)
        leaf, _ = self.view(node)
        integer = not node.dtype.floating
        operation = ('arm_half_load' if node.dtype.value in {'f16', 'bf16'} else
                     ('arm_integer_load' if integer else 'arm_packed_load'))
        value = self.emit(body, operation, 'vi32' if integer else 'vf32', predicate,
                         self.const(body, 0), source_offset, self.const(body, True, 'bool'),
                         splat=False, input=self.inputs[leaf], storage=node.dtype.value)
        if key is not None:
            self.reused_reads[key] = value
        return value

    def lower(self):
        from .output_fusion import root_output_groups as output_groups
        from .sve_output_domains import plan, lower
        from .sve_producer_reduction import plan as producer_plan, lower as producer_lower
        producer = producer_plan(self.kernel)
        domains = plan(self.kernel.outputs, self.lanes) if producer is None else None
        if producer is not None:
            statistics = {self.materialized[producer.reduction][0]}
            if set(self.workspace_buffers) != statistics or set(self.materialized) != {producer.reduction}:
                raise AssertionError('producer reduction must not own other private storage')
            self.materialized.clear()
            self.reductions.clear()
            self.workspace_buffers.clear()
            self.workspace_bytes = self.workspace_floats = 0
        strategies = tuple(self.output_strategy(node) for node in self.kernel.outputs)
        groups = (None,) if producer is not None or domains is not None else output_groups(
            self.kernel.outputs, {}, strategies)

        def output_group(group):
            if producer is not None:
                return producer_lower(self, producer)
            if domains is not None:
                return lower(self, domains)
            output_id, node = group[0]
            return self.output(node, output_id, outputs=group)

        analysis = AccessAnalysis()
        batches = []
        self.contiguous_reads = True
        for group in groups:
            self.read_axes = set()
            direct = output_group(group)
            requirements = frozenset((len(analysis.view(node).leaf.shape), analysis.view(node).axes[axis])
                                     for node, axis in self.read_axes)
            # A narrow or differently laid-out output must not force unrelated
            # output groups onto indirect reads. Groups with the same read-axis
            # geometry retain the preceding shared guard and amortize dispatch.
            if batches and batches[-1][0] == requirements:
                batches[-1][1].append(group)
                batches[-1][2].extend(direct)
                batches[-1][3].update(self.read_axes)
            else:
                batches.append((requirements, [group], direct, set(self.read_axes)))
        # Stable order keeps source hashes reproducible between processes.
        order = {node: i for i, node in enumerate(self.kernel.nodes)}
        body = []
        for _, batch, direct, axes in batches:
            guard = []
            condition = self.const(guard, True, 'bool')
            for node, axis in sorted(axes, key=lambda item: (order[item[0]], item[1])):
                stride = self.view_stride(node, axis, guard)
                unit = self.binary(guard, 'eq', stride, self.const(guard, 1), 'bool')
                condition = self.binary(guard, 'and', condition, unit, 'bool')
            opposite = self.emit(guard, 'logical_not', 'bool', condition)
            self.contiguous_reads = False
            indirect = [ins for group in batch for ins in output_group(group)]
            body += guard + [Instruction('if', args=(condition,), body=direct),
                             Instruction('if', args=(opposite,), body=indirect)]
        if self.packed_views or self.workspace_bytes or self.materialized:
            raise AssertionError('affine reads must not materialize or pack inputs')
        return self.make_program(body)
