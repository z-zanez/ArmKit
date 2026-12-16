"""Physical SME words per quantized K dimension and artifact-format replay."""
from contextlib import contextmanager
from contextvars import ContextVar

_PAD_FINAL_SCALE = ContextVar('aks_reconstruct_padded_final_scale', default=False)


def packed_words(k, scale):
    complete, tail = divmod(k, scale)
    last = min(k, scale) if tail and _PAD_FINAL_SCALE.get() else tail
    return complete * ((scale + 3) // 4) + (last + 3) // 4


def has_short_scale(kernel):
    for node in kernel.semantic_nodes:
        if node.op == 'block_scaled_matmul':
            k, scale = node.args[0].shape[-1], node.attr('block')[2]
            tail = k % scale
            if k > scale and tail and (tail + 3) // 4 < (scale + 3) // 4:
                return True
    return False


@contextmanager
def historical_packing():
    token = _PAD_FINAL_SCALE.set(True)
    try:
        yield
    finally:
        _PAD_FINAL_SCALE.reset(token)


def validate_recorded(kernel, validate, *args, **kwargs):
    """Replay either packing revision with the complete original validation."""
    try:
        return validate(*args, **kwargs)
    except ValueError:
        if _PAD_FINAL_SCALE.get() or not has_short_scale(kernel):
            raise
        with historical_packing():
            return validate(*args, **kwargs)
