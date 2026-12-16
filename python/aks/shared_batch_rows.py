"""Bounded row packing for structured products sharing one right operand."""
import math
from .ir import Kernel, input_tensor
from .lowering import Instruction
from .region_sme import (RegionOperand, WorkspaceInt8Lowerer,
                           WorkspaceFloat16Lowerer, WorkspaceBFloat16Lowerer)
from .sme_operand_fusion import pack_word_expression
def eligible(driver, node):
    a, b = node.args
    return (node.op == 'batched_matmul' and a.dtype.value in {'bf16', 'f16', 'i8'}
            and all(type(n) is int and n > 0 for n in (*a.shape, *b.shape, *node.shape))
            and math.prod(node.shape[:-2]) == math.prod(a.shape[:-2]) > 1
            and math.prod(b.shape[:-2]) == 1
            and a.shape[-2] % min(driver.lanes, driver.target.sme_bits // 32) == 0
            and driver.row_epilogue is None and node not in driver.resident_matrices
            and a not in driver.packed_read_operands)


def group_count(driver, node):
    if not eligible(driver, node):
        return 1
    batches = math.prod(node.shape[:-2])
    rows = node.shape[-2]
    capacity = 4 * (driver.target.sme_bits // 32)
    # Keep one physical row band regardless of total batch count. Whole groups
    # preserve packing predicates and avoid a separate remainder executable.
    return next((g for g in range(min(batches, capacity // rows), 1, -1)
                 if batches % g == 0), 1)


class Rows(RegionOperand):
    def __init__(self, driver, operand, first):
        super().__init__(driver, operand, ())
        self.first = first

    def vector_expression(self, node, indices, axis, predicate, body, cache):
        row = self.driver.binary(body, 'add', self.first, indices[0])
        coordinates = self.driver.unravel(self.operand.shape[:-1], row, body)
        source_axis = len(self.operand.shape) - (2 if axis == 0 else 1)
        return self.driver.vector_expression(self.operand, (*coordinates, indices[1]),
                                             source_axis, predicate, body, cache)

    def packed_word(self, *args):
        return None


def lower(driver, node):
    count = group_count(driver, node)
    if count == 1:
        return None
    a, b = node.args
    rows = count * a.shape[-2]
    left = input_tensor('left', (rows, a.shape[-1]), a.dtype)
    right = input_tensor('right', b.shape[-2:], b.dtype)
    cls = {'i8': WorkspaceInt8Lowerer, 'f16': WorkspaceFloat16Lowerer,
           'bf16': WorkspaceBFloat16Lowerer}[a.dtype.value]
    child = cls(Kernel('region_matrix', left @ right), driver.product_schedule(node), driver.target)
    child.value = driver.value
    packed_right = driver.packed_read_operands.get(b)
    groups = math.prod(node.shape[:-2]) // count
    retained_bytes = child.a_bytes * groups
    retain_left = (a in driver.packing_once and driver.packing_first is not None
                   and retained_bytes <= min(65536, 4 * math.prod(a.shape)))
    scratch = [driver.reserve_workspace(retained_bytes if retain_left else child.a_bytes),
               driver.reserve_workspace(child.b_bytes) if packed_right is None else packed_right]
    prefix = [driver.workspace_begin(node)]
    child.operand_bases = [driver.workspace_base(prefix, base) for base in scratch]
    if packed_right is None:
        evaluator = RegionOperand(driver, b, tuple(driver.const(prefix, 0) for _ in b.shape[:-2]))
        packing = [Instruction('workspace_begin', attrs={'buffer': scratch[1]})]
        packing += pack_word_expression(child, right, 1, child.b_base, evaluator=evaluator)
        if b in driver.packing_once and driver.packing_first is not None:
            prefix.append(Instruction('if', args=(driver.packing_first,), body=packing,
                                      attrs={'invariant_packing': True}))
        else:
            prefix += packing
    output = driver.workspace_base(prefix, driver.materialized[node][0])
    group = driver.value('i64')
    body = [] if retain_left else [Instruction('workspace_begin', attrs={'buffer': scratch[0]})]
    if retain_left:
        # This marks the complete allocation once; each group overwrites only
        # its own slice, so a group-local marker would kill other live slices.
        prefix.append(Instruction('if', args=(driver.packing_first,),
            body=[Instruction('workspace_begin', attrs={'buffer': scratch[0]})]))
        offset = driver.binary(body, 'mul', group, driver.const(body, child.a_bytes))
        child.operand_bases[0] = driver.binary(body, 'add', child.operand_bases[0], offset)
    first = driver.binary(body, 'mul', group, driver.const(body, rows))
    packing = pack_word_expression(child, left, 0, 0, evaluator=Rows(driver, a, first))
    if retain_left:
        body.append(Instruction('if', args=(driver.packing_first,), body=packing,
                                attrs={'invariant_batch_packing': groups}))
    else:
        body += packing
    displacement = driver.binary(body, 'mul', first, driver.const(body, b.shape[-1] * 4))
    child.output_base = driver.binary(body, 'add', output, displacement)
    body += driver.matrix_stream(child, node, (*child.operand_bases, child.output_base))
    return prefix + [Instruction('for', attrs={'iv': group,
        'extent': groups}, body=body)]
