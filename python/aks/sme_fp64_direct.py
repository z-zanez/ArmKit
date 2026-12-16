"""Direct streaming reads for bounded low-reuse FP64 products on FA64 targets."""
from dataclasses import replace
from .lowering import Instruction
from .sme_fp64 import FP64SMELowerer


def eligible(kernel, schedule, target):
    return _eligible(kernel, schedule, target, single_pass=True, cached_axis=True,
                     traffic_budget=True)


def _eligible(kernel, schedule, target, *, single_pass, cached_axis=False, traffic_budget=False):
    if (schedule.matrix_engine != 'sme' or schedule.threads != 1 or schedule.shared_packing
            or schedule.direct_rhs or schedule.tile_group or 'sme-fa64' not in target.features
            or schedule.packed_layout != 'panel-major' or schedule.reduction_unroll != 1
            or schedule.load_ahead or schedule.k_pipeline
            or not target.sme_bits or not kernel.is_concrete or len(kernel.outputs) != 1
            or kernel.outputs[0].op != 'matmul'
            or any(n.dtype.value != 'f64' or n.op not in {'input', 'index', 'transpose', 'matmul'}
                   for n in kernel.nodes)):
        return False
    dot = kernel.outputs[0]
    m, n = dot.shape
    k = dot.args[0].shape[1]
    if min(m, n, k) <= 0:
        return False
    lanes = target.sme_bits // 64
    if all(d <= 8 * lanes for d in (m, n, k)):
        return True
    bm, bn, _ = schedule.tile
    # With one output pass, packing cannot amortize operand reuse across tiles.
    if single_pass and m <= bm and n <= bn:
        return True
    passes = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
    # Extend the accepted square's output-pass and operand-volume envelope.
    # Short K can spend the same reduction-work budget on more output tiles.
    bounded_work = passes <= 8 or (traffic_budget and passes * k <= 8 * (8 * lanes))
    if bounded_work and k * (m + n) <= 2 * (8 * lanes) ** 2:
        return True
    if not cached_axis:
        return False
    from .cache_locality import private_l2_bytes

    cache = private_l2_bytes(target)
    if not cache or cache <= 0:
        return False
    return ((m <= bm and 8 * m * k <= cache // 4)
            or (n <= bn and 8 * n * k <= cache // 4))


class DirectFP64SMELowerer(FP64SMELowerer):
    def __init__(self, kernel, schedule, target):
        target.require('sme-fa64')
        super().__init__(kernel, schedule, target)

    def load_operands(self, body, a_tiles, b_tiles, kk, *, direct_rhs=False):
        vectors = []
        for axis, tiles in enumerate((a_tiles, b_tiles)):
            operand = self.dot.args[axis]
            leaf, _ = self.view(operand)
            stride = self.view_stride(operand, axis, body)
            current = []
            for coordinate, active, predicate, _ in tiles:
                valid = self.binary(body, 'gt', active, self.const(body, 0), 'bool')
                safe = self.emit(body, 'select', 'i64', valid, coordinate, self.const(body, 0))
                indices = (safe, kk) if axis == 0 else (kk, safe)
                position = self.view_offset(operand, indices, body)
                current.append(self.emit(body, 'arm_f64_load', 'vf64', predicate, position, stride,
                    input=self.inputs[leaf], contiguous=self.direct[axis], fa64_direct=True))
            vectors.append(current)
        return vectors

    def prune_empty_loads(self, body):
        constants, empty = {}, set()

        def prune(block):
            result = []
            for ins in block:
                if ins.op == 'constant':
                    constants[ins.result] = ins.attrs['value']
                elif ins.op == 'arm_f64_predicate' and ins.args[0] in constants:
                    if constants[ins.args[0]] <= 0:
                        empty.add(ins.result)
                if ins.op == 'arm_f64_load' and ins.args[0] in empty:
                    # An empty zeroing load has no memory effect, even for asm gathers.
                    zero = self.const(result, 0.0, 'f64')
                    result.append(Instruction('arm_f64_splat', ins.result, (zero,)))
                else:
                    result.append(replace(ins, body=prune(ins.body)) if ins.body else ins)
            return result

        return prune(body)

    def lower(self):
        guard, conditions = [], []
        for axis, operand in enumerate(self.dot.args):
            stride = self.view_stride(operand, axis, guard)
            unit = self.binary(guard, 'eq', stride, self.const(guard, 1), 'bool')
            other = self.emit(guard, 'logical_not', 'bool', unit)
            conditions.append((other, unit))
        body = list(guard)
        # Specialize access outside the output and reduction loops, using strides only.
        for a in (False, True):
            for b in (False, True):
                self.direct = (a, b)
                condition = self.emit(body, 'logical_and', 'bool', conditions[0][a], conditions[1][b])
                body.append(Instruction('if', args=(condition,), body=self.output_body()))
        program = self.make_program(body, workspace_bytes=0)
        program.body = self.prune_empty_loads(program.body)
        return program
