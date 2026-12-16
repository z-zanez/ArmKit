# ArmKit DSL Programming Guide

[Chinese edition](kernel-tutorial.zh-CN.md)

ArmKit uses Python functions to describe kernels that run on Arm CPUs. A kernel describes which elements to read, how to combine their values, and where to write the result. The host supplies the arrays, specifies the work to cover, and invokes the kernel.

**Topics**  [Kernels and grids](#grid) · [Tensor expressions](#tensor) · [Block access](#tiles) · [Control flow](#control) · [Invocation and deployment](#calls)

<a id="grid"></a>

## 1. Kernels, instances, and grids

### Basic concepts

| Construct | Meaning |
| --- | --- |
| `@jit` | Define a callable kernel from a Python function. |
| `Buffer` | Refer to storage supplied by the caller. |
| Grid | A tuple giving the number of instances along each axis. `(n,)` launches n instances on one axis. `(m, n)` launches m × n instances on two axes. |
| Program instance | One execution of the kernel body at a grid coordinate. |
| `program_id(axis)` | Read the zero-based instance coordinate along one grid dimension. The index expressions in the kernel map that coordinate to elements of an array. |
| Data blocks and array indices | Each instance handles a group of elements. For a one-dimensional block of width `width`, the first index is `program_id(0) * width`. |
| `kernel[grid](*args)` | Launch the kernel over the grid. |
| `with kernel:` | Scope the kernel's resources. Direct invocation performs the same computation. Leaving the context releases kernel resources. |

Choose the grid dimensions to match the work partition. A matrix can use a one-dimensional grid of row ranges or a two-dimensional grid of rectangular tiles.

### Example · Elementwise transform

With 113 elements and a width of 32, four instances cover the output. The first two instances cover `x[0:32]` and `x[32:64]`. The last generates indices 96 through 127, of which only 96 through 112 are valid.

```python
import numpy as np
from aks import Buffer, arange, jit, load, program_id, store

@jit
def affine(x: Buffer, y: Buffer, width=32):
    # Translate the instance coordinate to element indices.
    index = program_id(0) * width + arange(width)
    # Mask indices outside the last block.
    valid = index < x.shape[0]
    value = load(x, index, mask=valid, other=0)
    store(y, index, 2 * value + 1, mask=valid)

x = np.arange(113, dtype="f4")
y = np.empty_like(x)
width = 32
grid = ((x.size + width - 1) // width,)
with affine:
    affine[grid](x, y, width)
```

At inactive indices, the load returns `other=0` and the store skips the write. Instances may read overlapping inputs. Give each output element one writer when using ordinary stores.

<a id="tensor"></a>

## 2. Tensor expressions

### Tensor values and buffers

A buffer refers to caller-owned storage. A load produces a tensor value, and arithmetic on it produces another value. Use a store to modify a buffer. Kernels that return tensors deliver the result directly to the caller.

### Shapes and broadcasting

ArmKit follows NumPy broadcasting rules. In elementwise addition, broadcasting determines which element to read from each operand at each output position. Align operand shapes from the right. Treat missing leading axes as length one. Equal extents use matching indices. If an extent is one, reuse its sole element along that axis and use the other extent in the result. Any other pair of extents is incompatible.

| Operands | Result | How values are used |
| --- | --- | --- |
| `(3, 5)` and `(5,)` | `(3, 5)` | All rows share the same five-element vector. |
| `(3, 5)` and `(3, 1)` | `(3, 5)` | Each row reuses its own value across five columns. |
| `(3, 5)` and `(3,)` | Incompatible | The trailing extents are 5 and 3. Use shape `(3, 1)` to supply one value per row. |

### Reductions and computation types

On a matrix of shape `(rows, cols)`, `x.sum(1)` returns shape `(rows,)`. Keeping the reduced axis gives shape `(rows, 1)`, which broadcasts across the columns.

```python
from aks import jit

@jit
def center(x):
    # Keep one mean per row with a singleton column axis.
    mean = x.sum(1, keepdims=True) / x.shape[1]
    return x - mean
```

Place a conversion at the point where the type should change. For example, `x.cast("f32").sum(1)` converts before summing, while `x.sum(1).cast("f32")` converts the result.

### Element selection and neighborhoods

Use `select(condition, a, b)` to choose values element by element. To suppress a memory access, pass its mask to the load or store. `select` determines which value contributes to the result. To prevent an out-of-bounds read or write, apply `mask` directly to `load` or `store`.

Shifted slices describe neighboring inputs for each output. For an input of shape `(h, w)`, this stencil returns the interior of shape `(h - 2, w - 2)`.

```python
from aks import jit

@jit
def laplace(a):
    # Align the left and right neighbors with the interior points.
    horizontal = a[1:-1, :-2] + a[1:-1, 2:]
    # Read the corresponding upper and lower neighbors.
    vertical = a[:-2, 1:-1] + a[2:, 1:-1]
    return horizontal + vertical - 4 * a[1:-1, 1:-1]
```

<a id="tiles"></a>

## 3. Block access and logical tiles

`load` and `store` perform elementwise indexed memory access through an index tensor. A masked load returns `other` at inactive positions. A masked store writes only active positions. `load_block(buffer, offsets, shape)` and `store_block(buffer, offsets, value)` access rectangular regions from an origin offset and a block shape. For example, `load_block(a, (i, j), (rows, cols))` reads a tile of shape `(rows, cols)` starting at `a[i, j]`. Rectangular loads zero-fill outside the array and stores write the intersection with the destination.

An integer parameter fixes a logical tile size. A default such as `query_rows=Tile("q", 1)` associates the size with an input axis. The caller can supply a size or let ArmKit select it. The third argument `"reduction"` marks a reduction axis. A grid callback receives array shapes and resolved parameter values in `meta`, keyed by kernel parameter name. For example, `meta["query_rows"]` gives the tile size selected for this launch, and `meta["c"].shape` gives the full output shape.

For a 29 × 47 output and 16 × 32 output tiles, the grid is (2, 2). Instance (1, 0) writes rows 16 through 28 and columns 0 through 31.

```python
import numpy as np
from aks import Buffer, constant_table, jit, load_block, program_id, store_block

@jit
def gemm(a: Buffer, b: Buffer, c: Buffer, rows=16, cols=32, depth=8):
    # Map grid coordinates to the first row and column in c.
    i = program_id(0) * rows
    j = program_id(1) * cols
    # Create an all-zero tensor with the output tile shape.
    acc = constant_table((0.0,)).broadcast_to((rows, cols))
    for panel in range((a.extent(1) + depth - 1) // depth):
        k = panel * depth
        left = load_block(a, (i, k), (rows, depth))
        right = load_block(b, (k, j), (depth, cols))
        acc = acc + left @ right
    store_block(c, (i, j), acc)

def grid(meta):
    rows, cols = meta["rows"], meta["cols"]
    # Read the output shape from the arguments of this launch.
    m, n = meta["c"].shape
    return ((m + rows - 1) // rows, (n + cols - 1) // cols)

a = np.ones((29, 19), dtype="f4")
b = np.ones((19, 47), dtype="f4")
c = np.empty((29, 47), dtype="f4")
with gemm:
    gemm[grid](a, b, c)
```

<a id="control"></a>

## 4. Control flow and composition

A variable updated in a loop carries its new value into the next iteration. For a tensor state, `state.updated(i, value)` returns a state with the given element replaced.

```python
from aks import jit

@jit
def low_pass(initial, signal):
    # Both arguments are vectors of equal length. Retain initial[0].
    state = initial
    for i in range(1, signal.shape[0]):
        value = state[i - 1] * 0.75 + signal[i - 1] * 0.25
        # The next iteration reads the updated state.
        state = state.updated(i, value)
    return state
```

A static argument has one value for the whole invocation. For example, `if causal:` selects whether the Attention kernel applies a causal mask. Use `select(key_index <= query_index, score, lowest)` when each score depends on the positions of its key and query. Put reusable computations in an `@kernel` helper and return values to its caller. In the [Attention example](../examples/source_block_attention.py), each query tile computes output rows for one head. For each key block, `_update_key_block` updates the running row maximum (`row_max`), sum of unnormalized weights (`row_sum`), and weighted value sum (`output_numerator`). The output is `output_numerator / row_sum`.

With `causal=True`, the first loop visits full key blocks visible to every query in the tile. The second visits the remaining potentially visible blocks and checks individual keys against the sequence boundary and query position. `mask_scores` applies the lowest finite FP32 value, `F32_LOWEST`, before the row maximum. `mask_weights` zeros invalid weights after exponentiation.

<a id="calls"></a>

## 5. Invocation, reuse, and deployment

### Direct invocation

When a kernel returns a tensor, read the result from the return value, as in `result = center(x)`. When a kernel writes through `store` or `store_block`, allocate the output array and pass it to the kernel. For example, after `gemm[grid](a, b, c)` in section 3 returns, `c` holds the matrix product.

On the first call, ArmKit selects or compiles a version using the array shapes, data types, and static kernel arguments. Later calls can supply different arrays and reuse the compiled version when the call requirements match. To reuse a kernel across several calls, place them in the same `with` block. Leaving the block releases the kernel's resources. If you manage the lifetime explicitly, call `close()` when you finish using the kernel.

### Repeated execution with `prepare()`

When calls share the same input and output buffers, `prepare(...)` binds the arrays and sets up the workspace once. It returns a callable object. Each invocation reads the current contents of the bound arrays and reuses the prepared resources. With the definitions and arrays from section 3, replace the final call with the following block.

```python
with gemm:
    with gemm[grid].prepare(a, b, c) as run:
        run()      # With ones in a and b, each element of c is 19.
        a.fill(2)  # Update the bound input buffer in place.
        run()      # Read the updated a and write 38 to every element of c.
```

A prepared call binds specific array objects. Assigning another array to the name `a` leaves `run()` bound to the original array. To use the new array, pass it to a direct invocation or prepare a new call. Both executions above write to `c`. Use `c.copy()` before the second execution if you need to keep the first result.

### Export and deployment

To use a compiled kernel in another process, export the version for the required input signature to a directory. In this example, the array passed to `center.prepare(x)` determines the input signature. The process loading the bundle supplies its own data. The target machine must support the instructions used by the compiled kernel. Loading requires neither the original DSL function nor a compiler.

```python
from pathlib import Path
import numpy as np
from aks import load_function

destination = Path("center_f32")
x = np.zeros((3, 5), dtype="f4")
with center:
    with center.prepare(x) as call:
        call.export(destination)

# The deployment process supplies a new array with the exported signature.
with load_function(destination) as deployed:
    data = np.arange(15, dtype="f4").reshape(3, 5)
    result = deployed(data)
```

Use `jit(function, backend="llvm")` or `jit(function, backend="c")` to select a backend for an existing Python definition. A Python application can load the exported bundle as shown above. A C++ application can use `armkit_add_operator` in CMake to specify the DSL source file, entry point, and argument specification, then link the generated operator target into the application. [Python export example](../examples/source_lifecycle.py) · [C++ integration example](../examples/cpp_project)
