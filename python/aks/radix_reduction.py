"""Recover modular integer arithmetic from exact, unsigned radix expansions."""
from collections import Counter

from .lowering import Instruction


def _literal(t, n):
    return t.op == 'constant' and not t.shape and t.attr('value') == n


def _element(t, index):
    while t.op == 'select':
        cond, yes, no = t.args
        if cond.op != 'eq':
            return None
        seq, value = cond.args
        if (seq.op != 'arange' or seq.shape != (8,) or seq.attr('start') != 0 or seq.attr('step') != 1
                or value.op != 'constant' or value.shape):
            return None
        t = yes if value.attr('value') == index else no
    return t if not t.shape else None


def _digit(node):
    if (node is None or node.op != 'cast' or node.dtype.value != 'u8'
            or node.args[0].dtype.value != 'f64' or node.args[0].op != 'sub'):
        return None
    total, product = node.args[0].args
    if product.op != 'mul' or not _literal(product.args[1], 256):
        return None
    carry = product.args[0]
    if (carry.op != 'floor' or carry.args[0].op != 'div'
            or carry.args[0].args[0] is not total or not _literal(carry.args[0].args[1], 256)):
        return None
    return total, carry


def _products(expr, fields):
    pending, pairs = [expr], Counter()
    while pending:
        t = pending.pop()
        if t.dtype.value != 'f64' or len(pending) + sum(pairs.values()) >= 64:
            return None
        if t.op == 'add':
            pending.extend(t.args)
        elif t.op == 'mul':
            if any(a.op != 'cast' or a.dtype.value != 'f64' or a.args[0] not in fields
                   for a in t.args):
                return None
            pairs[tuple(sorted(fields[a.args[0]] for a in t.args))] += 1
        else:
            return None
    return pairs


def plan(driver, sums, records):
    # The only observable digits must cover a complete little-endian word.
    if (not records or len(driver.kernel.outputs) != 1 or driver.kernel.outputs[0].shape != (8,)
            or driver.schedule.output_layout != 'contiguous'):
        return None
    inputs = [key for key in records if key[0].dtype.value == 'u8']
    fields = {node:(i, byte) for i,key in enumerate(inputs) for byte,node in records[key].items()}
    carry, bound, terms = None, 0, None
    for digit in range(8):
        split = _digit(_element(driver.kernel.outputs[0], digit))
        if split is None:
            return None
        total, next_carry = split
        if carry is not None:
            if total.op != 'add' or carry not in total.args:
                return None
            total = total.args[0] if total.args[1] is carry else total.args[1]
        if total not in sums:
            return None
        pairs = _products(total.args[0], fields)
        if not pairs:
            return None
        if terms is None:
            terms = [(a,b) for (a,i),(b,j) in pairs.elements() if i == j == 0]
        # Equality of coefficient multisets proves distributivity modulo
        # 2**64 even when terms are reassociated or the operands are swapped.
        expected = Counter(tuple(sorted(((a,i),(b,digit-i))))
                           for a,b in terms for i in range(digit+1))
        if pairs != expected:
            return None
        bound += sum(pairs.values()) * total.args[0].shape[0] * 255**2
        if bound > 2**53:
            return None
        bound //= 256
        carry = next_carry
    return [(inputs[a], inputs[b]) for a,b in terms]


def lower(d, terms, length):
    result, inner = [], []
    row, acc, done = d.value('i64'), d.value('vi64'), d.value('vi64')
    zero = d.emit(result, 'arm_f64_word_zero', 'vi64')
    full = d.emit(result, 'arm_f64_all_true', 'vpred64')
    count, tail = divmod(length, d.lanes)

    def accumulate(block, start, mask, live, value):
        words = {}
        for pair in terms:
            for leaf, offset in pair:
                if (leaf, offset) not in words:
                    address = d.binary(block, 'add', start, d.const(block, offset))
                    words[leaf, offset] = d.emit(block, 'arm_f64_record_load', 'vi64', mask,
                        address, input=d.inputs[leaf], active_bytes=live * 8)
            x,y = pair
            value = d.emit(block, 'arm_f64_word_mla', 'vi64', full, value, words[x], words[y])
        return value

    if count:
        start = d.binary(inner, 'mul', row, d.const(inner, 8 * d.lanes))
        update = accumulate(inner, start, full, d.lanes, acc)
        result.append(Instruction('reduce_group', args=(update,), attrs=dict(iv=row, extent=count,
            accs=(acc,), results=(done,), initials=(zero,)), body=inner))
    else:
        done = zero
    if tail:
        mask = d.emit(result, 'arm_f64_predicate', 'vpred64', d.const(result, tail))
        done = accumulate(result, d.const(result, 8 * count * d.lanes), mask, tail, done)
    result.append(Instruction('arm_f64_word_sum_store', args=(full, done), attrs={'output':0}))
    return result
