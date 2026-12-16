"""Small live accumulators: query panels outside the online key loop."""
from aks import Buffer, arange, constant_table, load_block, program_id, select, store_block

def attention(q: Buffer, k: Buffer, v: Buffer, output: Buffer,
              query_rows=320, key_rows=160, causal=False, probability_dtype='f32', inner_rows=32, exp_approximation=None):
    head, first = program_id(1), program_id(0)*query_rows
    dimension = q.shape[2]
    value_width = v.shape[2]
    remaining = q.extent(1)-first
    valid_rows = select(remaining < query_rows, remaining, query_rows)
    parts = (valid_rows+inner_rows-1)//inner_rows
    for part in range(parts):
        query_start = first+part*inner_rows
        query = load_block(q, (head, query_start, 0), (1, inner_rows, dimension)).reshape(inner_rows, dimension)
        lowest = -3.4028234663852886e38
        maximum = constant_table((lowest,)).broadcast_to((1, inner_rows))
        normalizer = constant_table((0.0,)).broadcast_to((1, inner_rows))
        accumulator = constant_table((0.0,)).broadcast_to((inner_rows, value_width))
        query_index = query_start+arange(inner_rows).reshape(1, inner_rows)
        blocks = (k.extent(1)+key_rows-1)//key_rows
        if causal:
            visible = (query_start+inner_rows+key_rows-1)//key_rows
            blocks = select(visible < blocks, visible, blocks)
        for block in range(blocks):
            start = block*key_rows
            key = load_block(k, (head, start, 0), (1, key_rows, dimension)).reshape(key_rows, dimension)
            value = load_block(v, (head, start, 0), (1, key_rows, value_width)).reshape(key_rows, value_width)
            scores = (key @ query.T)*(dimension**-0.5)
            key_index = start+arange(key_rows).reshape(key_rows, 1)
            valid = key_index < k.extent(1)
            if causal:
                valid = valid & (key_index <= query_index)
            scores = select(valid, scores, lowest)
            block_maximum = scores.max(0, keepdims=True)
            next_maximum = select(maximum > block_maximum, maximum, block_maximum)
            correction = (maximum-next_maximum).exp(approximation=exp_approximation)
            probability = (scores-next_maximum).exp(approximation=exp_approximation)
            if causal or k.shape[1] % key_rows != 0:
                probability = select(valid, probability, 0.0)
            normalizer = normalizer*correction+probability.sum(0, keepdims=True)
            accumulator = accumulator*correction.T+probability.cast(probability_dtype).T @ value
            maximum = next_maximum
        if k.shape[1] > 0:
            accumulator = accumulator/normalizer.T
        store_block(output, (head, query_start, 0),
                    accumulator.reshape(1, inner_rows, value_width))
