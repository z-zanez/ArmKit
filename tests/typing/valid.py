from typing import Any
from typing_extensions import assert_type
from aks import (Buffer, CompiledFunction, JITFunction, Kernel, PreparedFunction, Tensor,
                 arange, block_scaled_matmul, input_tensor, jit, kernel, load,
                 num_programs, program_id, select, store)
from aks import load_block, store_block
from aks import atomic_and, atomic_or, atomic_xor, atomic_min, atomic_max
from aks.source_grid import CompiledGrid, GridFunction, PreparedGrid, GridArtifact
from aks.jit import FunctionArtifact
from aks import TensorType

def inspect_integer_atomics(source: Buffer, index: Tensor, value: Tensor, mask: Tensor) -> None:
    assert_type(atomic_and(source, index, value, mask=mask, order='relaxed'), Tensor)
    assert_type(atomic_or(source, index, value, mask=mask, order='acquire'), Tensor)
    assert_type(atomic_xor(source, index, value, mask=mask, order='release'), Tensor)
    assert_type(atomic_min(source, index, value, mask=mask, order='acq_rel'), Tensor)
    assert_type(atomic_max(source, index, value, mask=mask, order='seq_cst'), Tensor)

@kernel
def normalize(x: Tensor) -> Tensor:
    shifted = x - x.max(axis=1, keepdims=True)
    return shifted.exp() / shifted.exp().sum(axis=1, keepdims=True)

@kernel
def staged_equality(x: Tensor) -> Tensor:
    return select(x == 0, x + 1, x)

@jit(backend='llvm')
def transform(values: Buffer, result: Buffer, block: int = 32) -> Tensor:
    index = program_id(0) * block + arange(block)
    value = load(values, index, mask=index < values.shape[0], other=0)
    store(result, index, value * 2, mask=index < result.shape[0])
    return value.sum()

def inspect_api(host: Any) -> None:
    x = input_tensor('x', (4, 8))
    assert_type(x, Tensor)
    assert_type(normalize.trace(x), Kernel)
    assert_type(x.eq(0), Tensor)
    values, indices = x.topk(2, axis=1)
    assert_type(values, Tensor)
    assert_type(indices, Tensor)
    assert_type(select(x > 0, x, 0), Tensor)
    assert_type(x.cast('i8', rounding='nearest_even', saturate=True), Tensor)
    a = input_tensor('a', (16, 32), 'i8')
    b = input_tensor('b', (32, 32), 'i8')
    scale = input_tensor('scale', (1, 1))
    assert_type(block_scaled_matmul(a, b, scale, scale, block=(16, 32, 32)), Tensor)
    assert_type(num_programs(0), int)
    assert_type(transform, JITFunction)
    assert_type(transform.compile(host, host), CompiledFunction)
    assert_type(transform.prepare(host, host), PreparedFunction)
    assert_type(transform[4], GridFunction)
    assert_type(transform[lambda meta: ((meta['values'].size + meta['block'] - 1) // meta['block'],)], GridFunction)
    assert_type(transform[4].compile(host, host), CompiledGrid)
    assert_type(transform.compile_artifact(TensorType((35,)), TensorType((35,))), FunctionArtifact)
    artifact = transform[4].compile_artifact(TensorType((35,)), TensorType((35,)))
    assert_type(artifact, GridArtifact)
    artifact.export('grid-export', workers=2)
    with transform[4].prepare(host, host) as call:
        assert_type(call, PreparedFunction)
    assert_type(transform[4].prepare(host, host), PreparedGrid)

@jit
def block_transform(source: Buffer, destination: Buffer) -> Tensor:
    values = load_block(source, (0, 0), (4, 8))
    store_block(destination, (0, 0), values)
    store_block(destination, (0, 0), 0.0, block_shape=(4, 8))
    return values

def inspect_block_api(source: Buffer) -> None:
    assert_type(load_block(source, (0, 0), (4, 8)), Tensor)
    assert_type(source.extent(0), Tensor)
    assert_type(source.indices(0), Tensor)

@kernel
def combine_add(left: Tensor, right: Tensor) -> Tensor:
    return left + right

@kernel
def combine_pair(a: Tensor, b: Tensor, c: Tensor, d: Tensor) -> tuple[Tensor, Tensor]:
    return a + c, b + d

def inspect_associative_api(x: Tensor) -> None:
    from aks import reduce, associative_scan
    assert_type(reduce(x, 0, combine_add), Tensor)
    assert_type(associative_scan(x, 0, combine_add), Tensor)
    assert_type(reduce((x, x), 0, combine_pair), tuple[Tensor, ...])
    assert_type(associative_scan((x, x), 0, combine_pair), tuple[Tensor, ...])
