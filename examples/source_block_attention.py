"""FlashAttention forward on LX2, expressed as an ordinary ArmKit block program."""
from aks import Buffer, Tile, arange, constant_table, kernel, load_block, program_id, select, store_block


F32_LOWEST = -3.4028234663852886e38


@kernel
def _update_key_block(query, key, value, row_max, row_sum, output_numerator, valid,
                      mask_scores, mask_weights, probability_dtype, exp_approximation):
    scores = (query @ key.T) * (query.shape[1] ** -0.5)
    if mask_scores:
        scores = select(valid, scores, F32_LOWEST)
    block_max = scores.max(1, keepdims=True)
    next_row_max = select(row_max > block_max, row_max, block_max)
    correction = (row_max - next_row_max).exp(approximation=exp_approximation)
    weights = (scores - next_row_max).exp(approximation=exp_approximation)
    if mask_weights:
        weights = select(valid, weights, 0.0)
    row_sum = row_sum * correction + weights.sum(1, keepdims=True)
    output_numerator = output_numerator * correction + weights.cast(probability_dtype) @ value
    return next_row_max, row_sum, output_numerator


def attention(q: Buffer, k: Buffer, v: Buffer, output: Buffer,
              query_rows=Tile('q', 1), key_rows=Tile('k', 1, 'reduction'),
              causal=False, probability_dtype='bf16', exp_approximation=None):
    head, first_query = program_id(1), program_id(0) * query_rows
    dimension, value_width = q.shape[2], v.shape[2]
    query = load_block(q, (head, first_query, 0), (1, query_rows, dimension)).reshape(query_rows, dimension)
    row_max = constant_table((F32_LOWEST,)).broadcast_to((query_rows, 1))
    row_sum = constant_table((0.0,)).broadcast_to((query_rows, 1))
    output_numerator = constant_table((0.0,)).broadcast_to((query_rows, value_width))
    query_index = first_query + arange(query_rows).reshape(query_rows, 1)
    num_visible_blocks = (k.extent(1) + key_rows - 1) // key_rows
    num_fully_visible_blocks = 0
    if causal:
        causal_block_limit = (first_query + query_rows + key_rows - 1) // key_rows
        num_visible_blocks = select(causal_block_limit < num_visible_blocks, causal_block_limit, num_visible_blocks)
        if k.shape[1] >= key_rows and (q.shape[1] - 1) // query_rows * query_rows + 1 >= key_rows:
            full_blocks_at_first_query = (first_query + 1) // key_rows
            full_key_blocks = k.extent(1) // key_rows
            num_fully_visible_blocks = select(
                full_blocks_at_first_query < full_key_blocks, full_blocks_at_first_query, full_key_blocks)
            for block in range(num_fully_visible_blocks):
                start = block * key_rows
                key = load_block(k, (head, start, 0), (1, key_rows, dimension)).reshape(key_rows, dimension)
                value = load_block(v, (head, start, 0), (1, key_rows, value_width)).reshape(key_rows, value_width)
                row_max, row_sum, output_numerator = _update_key_block(
                    query, key, value, row_max, row_sum, output_numerator,
                    valid=True, mask_scores=False, mask_weights=False,
                    probability_dtype=probability_dtype, exp_approximation=exp_approximation)
    for remaining_block in range(num_visible_blocks - num_fully_visible_blocks):
        start = (num_fully_visible_blocks + remaining_block) * key_rows
        key = load_block(k, (head, start, 0), (1, key_rows, dimension)).reshape(key_rows, dimension)
        value = load_block(v, (head, start, 0), (1, key_rows, value_width)).reshape(key_rows, value_width)
        key_index = start + arange(key_rows).reshape(1, key_rows)
        valid = key_index < k.extent(1)
        if causal:
            valid = valid & (key_index <= query_index)
        row_max, row_sum, output_numerator = _update_key_block(
            query, key, value, row_max, row_sum, output_numerator,
            valid=valid, mask_scores=True, mask_weights=causal or k.shape[1] % key_rows != 0,
            probability_dtype=probability_dtype, exp_approximation=exp_approximation)
    if k.shape[1] > 0:
        output_numerator = output_numerator / row_sum
    store_block(output, (head, first_query, 0),
                output_numerator.reshape(1, query_rows, value_width))
