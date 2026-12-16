"""Bound scalar metadata carried through private workspace, never tensor data."""
from .memory_regions import ByteRange, workspace_access
from .arm_work import MATRIX_OPS, ZA_READS


_READ_ONLY = frozenset('''constant stride load cast bf16_decode
    add sub mul div idiv rem trunc_div minimum maximum
    bit_and bit_or bit_xor shift_left shift_right
    lt le gt ge eq ne and or select logical_and logical_or logical_xor logical_not
    abs sqrt exp log tanh sin cos floor ceil trunc round_even
    store store4 reference_read reference_write reference_vector_read reference_vector_write
    arm_predicate arm_predicate_bytes arm_predicate_halfs arm_predicate_words
    arm_full_predicate arm_splat arm_splat_i32 arm_index_i32
    arm_any arm_lane_predicate arm_extract arm_cast arm_half_bits arm_scalar_half_bits arm_bfloat_round
    arm_zip_halfs arm_za_zero arm_za_read arm_za_write arm_za_write_i32
    arm_load arm_store arm_store_i32 arm_store_byte arm_store_bool arm_source_halfs arm_stream_prefetch
    arm_f64_load arm_f64_store arm_f64_predicate arm_f64_all_true
    workspace_load arm_workspace_load arm_workspace_load_i32
    arm_packed_load arm_integer_load arm_half_load arm_load_i8 arm_load_f16
    arm_load_bf16 arm_f64_panel_load arm_za_workspace_load_horizontal'''.split())
_READ_ONLY |= frozenset('arm_'+op for op in (
    'add','sub','mul','div','fma','sqrt','abs','exp','fexpa','log','tanh',
    'sin','cos','floor','ceil','trunc','round_even','max','min','select',
    'lt','le','gt','ge','eq','ne','reduce_sum','reduce_max','reduce_min'))
_READ_ONLY |= frozenset('arm_integer_'+op for op in (
    'add','sub','mul','trunc_div','lt','le','gt','ge','eq','ne','select',
    'bit_and','bit_or','bit_xor','shift_left','shift_right','min','max'))
_READ_ONLY |= frozenset('arm_logical_'+op for op in ('and','or','xor','not')) | ZA_READS | MATRIX_OPS
_WRITES = frozenset('''workspace_store pack_store pack_store4 pack_store16bytes
    pack_store8halfs arm_workspace_store arm_workspace_store_i32 arm_f64_panel_store'''.split())
_WIDTH = {'bool':1, 'i32':4, 'i64':8}


class MemoryFacts:
    """Byte- and type-specific facts, discarded by every unproved write."""
    def __init__(self, capacity, vector_bytes, *, cells=None, budget=None):
        if (type(capacity) is not int or not 0 <= capacity < 1 << 63
                or type(vector_bytes) is not int or not 16 <= vector_bytes <= 256
                or vector_bytes % 16):
            raise ValueError('invalid workspace analysis geometry')
        self.capacity, self.vector_bytes = capacity, vector_bytes
        self.cells = dict(cells or {})
        self.budget = [20000] if budget is None else budget

    def copy(self):
        return MemoryFacts(self.capacity, self.vector_bytes, cells=self.cells, budget=self.budget)

    def join(self, other):
        result = self.copy()
        result.cells = {key:(min(value[0],other.cells[key][0]),max(value[1],other.cells[key][1]))
                        for key,value in self.cells.items() if key in other.cells}
        return result

    def load(self, ins, known):
        if ins.op != 'workspace_load' or ins.result.dtype not in _WIDTH:
            return None
        address = known.get(ins.args[0])
        if address is None or address[0] != address[1]:
            return None
        return self.cells.get((address[0], ins.result.dtype))

    def observe(self, ins, known, *, learn=True):
        op = ins.op
        if op in _READ_ONLY:
            return
        if op == 'arm_gather' or op == 'arm_scatter_store' and not any(
                name in ins.attrs for name in ('workspace','dynamic_workspace')):
            return
        region = (workspace_access(ins, known, self.capacity, self.vector_bytes)
                  if op in _WRITES else None)
        if region is None:
            self.cells.clear()
        else:
            self.cells = {key:value for key,value in self.cells.items()
                          if not ByteRange(key[0],key[0]+_WIDTH[key[1]]).overlaps(region)}
        if learn and op == 'workspace_store' and region is not None:
            address, value = ins.args
            span, fact = known.get(address), known.get(value)
            if (span is not None and span[0] == span[1] and value.dtype in _WIDTH
                    and fact is not None and len(self.cells) < 64):
                self.cells[span[0],value.dtype] = fact

    def before_loop(self, body, known, definitions, scalar, *, depth=0):
        """Invalidate loop-written cells before considering an arbitrary iteration.

        The scan never learns from stores or sampled data. Unknown writes,
        address ranges and analysis limits invalidate all retained cells.
        """
        known, definitions = dict(known), dict(definitions)
        for ins in body:
            self.budget[0] -= 1
            if self.budget[0] < 0 or depth > 64:
                self.cells.clear()
                return
            if ins.op in ('for','reduce','reduce_group'):
                extent = ins.attrs.get('extent')
                pair = (extent,extent) if type(extent) is int else known.get(extent)
                if pair is not None and pair[1] <= 0:
                    continue
                local = dict(known)
                if 'iv' in ins.attrs:
                    local[ins.attrs['iv']] = None if pair is None else (0,max(0,pair[1]-1))
                for value in (*ins.attrs.get('accs',()),ins.attrs.get('acc')):
                    if value is not None: local[value] = None
                self.before_loop(ins.body,local,definitions,scalar,depth=depth+1)
            elif ins.op in ('if','if_value','if_values','arm_stream','arm_tile','vector_phase'):
                # Scanning both arms can only discard extra facts. Do not let
                # one arm's local definitions prove writes in the other arm.
                split = ins.attrs.get('then_count',len(ins.body))
                self.before_loop(ins.body[:split],known,definitions,scalar,depth=depth+1)
                self.before_loop(ins.body[split:],known,definitions,scalar,depth=depth+1)
            elif ins.body:
                self.cells.clear()
            else:
                self.observe(ins,known,learn=False)
            if ins.result is not None:
                known[ins.result] = None if ins.body else scalar(ins,known,definitions)
                definitions[ins.result] = ins
            for result in ins.attrs.get('results',()):
                known[result] = None
