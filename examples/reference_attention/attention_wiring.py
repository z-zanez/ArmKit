"""Shared Attention stage wiring for concrete arrays and metadata-only views."""

from aks.types import DType


def _forward_regions(plan):
    tiles = (plan.query_shape[-2]+plan.tile[0]-1)//plan.tile[0]
    for index in range(plan.region_count):
        yield (tiles*index//plan.region_count*plan.tile[0],
               min(plan.query_shape[-2], tiles*(index+1)//plan.region_count*plan.tile[0]))


def _backward_regions(plan):
    p = plan.forward
    for owned, count, extent, tile in zip(('q', 'kv'), plan.region_counts,
                                        (p.query_shape[-2], p.key_shape[-2]), p.tile):
        tiles = (extent+tile-1)//tile
        for index in range(count):
            yield owned, (tiles*index//count*tile, min(extent, tiles*(index+1)//count*tile))


def _batch(array, batch):
    prefix = array.shape[:-2]
    indices = tuple(0 if extent == 1 else batch[len(batch)-len(prefix)+i] for i, extent in enumerate(prefix))
    return array[indices] if indices else array


def _forward_wiring(plan, inputs, outputs, buffers, append, external):
    q, k, v = (inputs[name] for name in ('q', 'k', 'v'))

    def emit(batch, row, column, m, n, first, last, *, phase=None):
        destination = external(outputs[0][batch][row:row+m], outputs[0], row=True)
        logsumexp = external(outputs[1][batch][row:row+m, None], outputs[1], row=True, trailing=1)
        if n == 0:
            append('empty', m, n, first, last, buffers, (destination, logsumexp))
            return
        index = (column // plan.tile[1]) % 2 if phase is None else phase
        fused = plan.fused_score(m, n, first, last)
        scores = None if fused else buffers['scores'][:m, :n]
        probability = buffers['probability'][:m, :n]
        current_m, current_l = buffers[f'm{index}'][:m], buffers[f'l{index}'][:m]
        previous_m, previous_l = buffers[f'm{1-index}'][:m], buffers[f'l{1-index}'][:m]
        alpha, previous_o = buffers['alpha'][:m], buffers[f'o{1-index}'][:m]
        current_o = destination if last else buffers[f'o{index}'][:m]
        values = dict(q=external(_batch(q, batch)[row:row+m], q, row=True),
                      k=external(_batch(k, batch)[column:column+n], k, column=True))
        if not fused:
            append('score', m, n, first, last, values, (scores,))
        value = external(_batch(v, batch)[column:column+n], v, column=True)
        if plan.dtype != DType.F32:
            converted = buffers['value'][:n]
            append('value', m, n, first, last, dict(v=value), (converted,))
            value = converted
        values.update(scores=scores, neg_inf=buffers['neg_inf'], previous_m=previous_m, previous_l=previous_l)
        if plan.masked:
            mask_view = inputs['mask_view']
            values['mask'] = external(mask_view[batch][row:row+m, column:column+n], mask_view,
                                      row=True, column=True, parent=inputs['mask'])
        if plan.causal:
            values.update(rows=external(buffers['rows'][row:row+m, None], buffers['rows'], row=True, trailing=1),
                          columns=external(buffers['columns'][None, column:column+n], buffers['columns'], column=True, trailing=1))
        normalized = (probability, current_m, current_l) + (() if first else (alpha,)) + ((logsumexp,) if last else ())
        append('score_normalize' if fused else 'normalize', m, n, first, last, values, normalized)
        values = dict(probability=probability, value=value, previous_o=previous_o,
                      alpha=alpha, denominator=current_l)
        append('accumulate', m, n, first, last, values, (current_o,))
    return emit


def _backward_wiring(plan, inputs, outputs, buffers, append, external, loops, owned, limits):
    p = plan.forward
    q, k, v, output, logsumexp, gradient = (inputs[name] for name in
                                          ('q', 'k', 'v', 'output', 'logsumexp', 'gradient'))
    if owned is None:
        for kind, destination in zip(('zeroq', 'zerok', 'zerov'), outputs):
            append(kind, 0, 0, {}, (destination,))
    else:
        for i in ((0,) if owned == 'q' else (1, 2)):
            if not outputs[i].size: continue

            def zero(batch, size, i=i):
                view = external(_batch(outputs[i], batch)[:size], outputs[i], row=i == 0, column=i != 0)
                append(('zeroqt', 'zerokt', 'zerovt')[i], size if i == 0 else 0,
                       0 if i == 0 else size, {}, (view,))
            shape = outputs[i].shape[:-2]
            batches = (1,)*(len(p.batch_shape)-len(shape))+shape
            loops.zero_tiles(zero, column=owned == 'kv', limits=limits, batch_shape=batches)

    def emit(batch, row, column, m, n, first, last):
        if n == 0: return
        query = external(_batch(q, batch)[row:row+m], q, row=True)
        key = external(_batch(k, batch)[column:column+n], k, column=True)
        value = external(_batch(v, batch)[column:column+n], v, column=True)
        upstream = external(gradient[batch][row:row+m], gradient, row=True)
        delta = buffers['delta'][:m]
        if first:
            saved = external(output[batch][row:row+m], output, row=True)
            append('delta', m, 0, dict(output=saved, gradient=upstream), (delta,))
            if p.dtype != DType.F32: append('query', m, 0, dict(x=query), (buffers['query'][:m],))
        fused = plan.fused_score(m, n)
        scores = None if fused else buffers['scores'][:m, :n]
        dp = buffers['dp'][:m, :n]
        probability, ds = buffers['probability'][:m, :n], buffers['ds'][:m, :n]
        score_values = dict(q=query, k=key)
        if not fused: append('score', m, n, score_values, (scores,))
        if p.dtype != DType.F32:
            append('key', 0, n, dict(x=key), (buffers['key'][:n],))
            append('value', 0, n, dict(x=value), (buffers['value'][:n],))
            query, key, value = buffers['query'][:m], buffers['key'][:n], buffers['value'][:n]
        append('dp', m, n, dict(gradient=upstream, value=value), (dp,))
        saved_lse = external(logsumexp[batch][row:row+m, None], logsumexp, row=True, trailing=1)
        values = dict(scores=scores, dp=dp, delta=delta, lse=saved_lse, neg_inf=buffers['neg_inf'])
        if p.masked:
            mask_view = inputs['mask_view']
            values['mask'] = external(mask_view[batch][row:row+m, column:column+n],
                                      mask_view, row=True, column=True, parent=inputs['mask'])
        if p.causal:
            values.update(rows=external(buffers['rows'][row:row+m, None], buffers['rows'], row=True, trailing=1),
                          columns=external(buffers['columns'][None, column:column+n], buffers['columns'], column=True, trailing=1))
        if fused: values.update(score_values)
        append('score_probability' if fused else 'probability', m, n, values, (probability, ds))
        common = dict(ds=ds, query=query, key=key, probability=probability, gradient=upstream)
        for kind, addition, height, width, destination in (
                ('dq', 'addq', m, p.query_shape[-1], external(_batch(outputs[0], batch)[row:row+m], outputs[0], row=True)),
                ('dk', 'addk', n, p.key_shape[-1], external(_batch(outputs[1], batch)[column:column+n], outputs[1], column=True)),
                ('dv', 'addv', n, p.value_shape[-1], external(_batch(outputs[2], batch)[column:column+n], outputs[2], column=True))):
            if (owned == 'q' and kind != 'dq') or (owned == 'kv' and kind == 'dq'): continue
            partial = buffers['partial'][:height, :width]
            append(kind, m, n, common, (partial,))
            append(addition, m if addition == 'addq' else 0, 0 if addition == 'addq' else n,
                   dict(current=destination, partial=partial), (destination,))
    return emit
