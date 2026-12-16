"""Prove unit physical increments through bounded reference-view coordinates."""
import math
from .ir import as_tensor
from .indexing import index_map

def physical_index(chain, digits):
    if digits is None or not chain:
        return None
    digits=list(digits)
    for view in chain:
        if view.op=='buffer_reshape':
            if view.shape!=view.args[0].shape:
                return None
        elif view.op=='buffer_index':
            digits=[as_tensor(start,'i32') if axis is None else as_tensor(start,'i32')+digits[axis]*step
                    for axis,start,step in index_map(view.args[0].shape,view.attr('index'))]
        elif view.op=='buffer_transpose':
            mapped=[None]*len(digits)
            for axis,parent in enumerate(view.attr('axes')):
                mapped[parent]=digits[axis]
            digits=mapped
        elif view.op=='buffer_broadcast_to':
            parent=view.args[0].shape
            digits=[as_tensor(0,'i32') if extent==1 else digits[len(view.shape)-len(parent)+axis]
                    for axis,extent in enumerate(parent)]
        else:
            return None
    result=as_tensor(0,'i32')
    for digit,extent in zip(digits,chain[-1].args[0].shape):
        result=result*extent+digit
    return result

def panel_snapshot(lowerer, node):
    """A bounded, pure FP32 snapshot already using the consumer panel layout."""
    consumers = getattr(lowerer, 'fp32_panel_choices', {}).get(node)
    if (not consumers or node.dtype.value != 'f32'
            or lowerer.target.sve_bits != lowerer.target.sme_bits
            or lowerer.resident_matrices):
        return False
    width = getattr(lowerer, 'block_panel_widths', {}).get(node, lowerer.matrix_schedule.tile[1])
    if width % lowerer.lanes or node.shape[-1] <= width:
        return False
    from .packed_tile_mask import total_mask
    from .masked_bounds import in_bounds
    scalars = tuple(n for n in lowerer.kernel.inputs if n.op == 'input' and not n.shape)
    return (node.args[-1].op == 'constant' and not node.args[-1].shape
            and all(total_mask(lowerer, value, readable_scalars=scalars)
                    for value in (node.args[2], node.args[-2]))
            and in_bounds(node.args[2], node.args[-2], math.prod(node.args[1].shape)))


def reverse_window(analysis, physical, axis, lanes, count):
    """A nonempty bounded mask pins this entire reversed group inside storage.

    Each group is one aligned lanes-wide block. An active valid element and
    a whole-block allocation prove both ends, including masked-off lane zero.
    Power-of-two lanes preserve the congruence under INT32 wrap.
    """
    if (type(lanes) is not int or lanes < 1 or lanes & (lanes - 1)
            or type(count) is not int or not 0 < count <= 2147483647
            or count % lanes or axis < 0):
        return False
    facts = analysis._group_facts(physical, axis, lanes, 0)
    return (facts is not None and facts.increment == -1
            and facts.modulus % lanes == 0 and facts.residue % lanes == lanes - 1)

def unit_view(lowerer,node,chain,digits,axis,analysis,*,snapshot=False):
    matrix = getattr(lowerer,'matrix_schedule',None) is not None
    # Only original snapshot reads admit the qualified matrix-panel path.
    # Other matrix preparation keeps its preceding register/transpose policy.
    if matrix and (not snapshot or not panel_snapshot(lowerer, node)):
        return None
    if node.dtype.value not in {'f32','i32'}:
        return None
    physical=physical_index(chain,digits)
    if physical is None:
        return None
    from .packed_tile_mask import total_mask
    scalars=tuple(n for n in lowerer.kernel.inputs if n.op=='input' and not n.shape)
    if not total_mask(lowerer,physical,readable_scalars=scalars):
        return None
    mapped_axis=axis-len(node.shape)+len(physical.shape)
    if mapped_axis<0:
        return None
    increment=analysis.group_increment(physical,mapped_axis,lowerer.lanes)
    # Matrix reverse reads require a whole-window proof, avoiding the branch
    # and gather fallback of the previously rejected broad reverse rule.
    allowed = increment == 1 or (increment == -1 and (not matrix or reverse_window(
        analysis, physical, mapped_axis, lowerer.lanes, math.prod(chain[-1].args[0].shape))))
    return (physical,increment) if allowed else None
