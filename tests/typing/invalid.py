from aks import Buffer, PreparedFunction, Tensor, atomic_load, block_scaled_matmul, jit, store

def misuse(x: Tensor, target: Buffer) -> None:
    x.sum(axis='last')  # expected: arg-type
    x.topk('four')  # expected: arg-type
    x.sqrtt()  # expected: attr-defined
    x.cast('int4')  # expected: arg-type
    call: PreparedFunction = x  # expected: assignment
    store(target, 0, 'not a number')  # expected: arg-type
    atomic_load(target, 0, order='release')  # expected: arg-type
    block_scaled_matmul(x, x, x, x, block=32)  # expected: arg-type
    jit(backend='cuda')  # expected: call-overload
