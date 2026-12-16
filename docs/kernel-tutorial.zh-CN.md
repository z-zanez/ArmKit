# ArmKit DSL 编程指南

ArmKit 用 Python 函数描述在 Arm CPU 上执行的算子。函数体描述一次计算要读哪些数据、怎样组合这些值，以及把结果写到哪里。宿主 Python 程序准备数组，指定计算覆盖的范围，并调用算子。

**按主题查阅**　[内核与网格](#grid) · [张量表达式](#tensor) · [块访问](#tiles) · [控制流](#control) · [调用与部署](#calls)

<a id="grid"></a>

## 1. 定义内核与程序实例

### 基本概念

| 概念或写法 | 含义 |
| --- | --- |
| 内核 `@jit` | 用 Python 函数定义一份计算。函数体描述一个程序实例要读取什么、计算什么、写到哪里。 |
| 缓冲区 `Buffer` | 调用者传给内核的数组存储。内核按下标读取输入，或把结果写入指定的输出位置。 |
| 网格 `grid` | 用元组指定各维的实例数。`(n,)` 是一维网格，共有 `n` 个实例。`(m, n)` 是二维网格，共有 `m × n` 个实例。 |
| 程序实例 | 内核在一个网格坐标上的一次执行。同一次调用中的各实例执行相同的函数体，各自取得自己的坐标。 |
| 网格坐标 `program_id(axis)` | 取当前实例在第 `axis` 维的编号，从 0 开始。对于网格 `(m, n)`，`program_id(0)` 取行块编号、`program_id(1)` 取列块编号，是一种常见约定。 |
| 数据块与数组下标 | 数据块是一个实例负责的一组元素。内核中的索引表达式把网格坐标映射到具体数组位置，例如，若每块宽度为 `width`，一维实例的起始下标可写成 `program_id(0) * width`。 |
| 内核调用 `kernel[grid](...)` | 宿主把网格和参数交给内核，让每个网格位置上的实例处理它负责的数据。 |
| `with kernel:` | 可以直接调用 `kernel[grid](...)`。用 Python 的 `with` 包住同一调用时，计算结果相同，ArmKit 会在退出该代码块时释放内核资源。`kernel` 表示调用者持有的内核对象。 |

网格按工作划分。一张二维矩阵按行分工时，可以用一维网格，让一个编号选择一组完整的行。按矩形块分工时，可以用二维网格，让两个编号分别选择行块和列块。

### 一维示例：对数组做逐元素变换

假设要对 113 个数分别计算 `y = 2 * x + 1`，每个实例处理最多 32 个元素。宿主用 `grid=(4,)` 启动四个实例。内核用 `编号 * 32` 计算起点，前两个实例分别处理 `x[0:32]` 和 `x[32:64]`，最后一个实例处理 `x[96:113]`。这些切片包含起点，右端点不计入范围。

```python
import numpy as np
from aks import Buffer, arange, jit, load, program_id, store

@jit
def affine(x: Buffer, y: Buffer, width=32):
    # 例如编号为 1 的实例生成下标 32 到 63。
    index = program_id(0) * width + arange(width)
    # 最后一个实例生成下标 96 到 127，其中只有 96 到 112 有效。
    valid = index < x.shape[0]
    value = load(x, index, mask=valid, other=0)
    store(y, index, 2 * value + 1, mask=valid)

x = np.arange(113, dtype="f4")
y = np.empty_like(x)
width = 32
grid = ((x.size + width - 1) // width,)  # 向上取整，本例得到一维网格 (4,)
with affine:
    affine[grid](x, y, width)
```

`load` 在 `valid` 为真的位置读取 `x`，其余位置取 `other=0`。`store` 使用同一个掩码，所以不会向 `y[113]` 及之后的位置写入。不同实例可以读取相同的输入。用普通 `store` 生成输出时，让每个位置由一个实例写入，避免并发覆盖。

<a id="tensor"></a>

## 2. 张量表达式

### 张量值与缓冲区

`Buffer` 表示调用者提供的存储。`load` 或 `load_block` 从中读取张量值。对值进行计算会产生新值。要更改输出缓冲区，请用 `store` 或 `store_block` 指定写入位置。如果内核通过 `return` 返回张量，调用者可以直接接收返回值。

### 形状与广播

ArmKit 沿用 numpy 的广播规则。两个张量相加时，每个输出位置各取一个左操作数和一个右操作数。**广播**规定两个操作数形状不同时，该位置从哪里取值。从最右边的维度开始对齐形状，缺少的前导维度视为长度 1。对应维度等长就按相同下标取值。如果一侧长度为 1，就在该维重复使用它唯一的值，结果取另一侧的长度。其余情况形状不兼容。

| 操作数形状 | 结果形状 | 取值方式 |
| --- | --- | --- |
| `(3, 5)` 与 `(5,)` | `(3, 5)` | 三行共用同一个五元素向量，每列取向量中对应的值。 |
| `(3, 5)` 与 `(3, 1)` | `(3, 5)` | 每行有自己的值，这个值用于该行的五列。 |
| `(3, 5)` 与 `(3,)` | 不兼容 | 最右维的长度分别为 5 和 3。若要每行使用一个值，将向量写成形状 `(3, 1)`。 |

### 归约与计算类型

归约把一个维度上的多个值合为一个值。对形状为 `(rows, cols)` 的张量，`x.sum(1)` 返回形状 `(rows,)`，而 `x.sum(1, keepdims=True)` 返回 `(rows, 1)`。下面保留列维度，使每行的均值能直接与该行的每个元素相减。

```python
from aks import jit

@jit
def center(x):
    # 若 x 有 3 行 5 列，这里得到 3 行 1 列，每行一个均值。
    mean = x.sum(1, keepdims=True) / x.shape[1]
    return x - mean  # 每行的 5 个元素分别减去该行均值
```

需要指定中间结果的计算类型时，在对应的运算前转换。例如 `x.cast("f32").sum(1)` 表达先转成 FP32 再求和，`x.sum(1).cast("f32")` 则在求和后转换结果。

### 条件选择与邻域表达式

`select(condition, a, b)` 对每个位置按条件选择一个值。访问边界时，要把有效条件传给 `load(..., mask=valid, other=0)` 或 `store(..., mask=valid)`。`select` 只屏蔽值在后续计算中的作用。要避免访问无效地址，必须把 `mask` 直接传给 `load` 或 `store`。

对于相邻元素之间的计算，可以用偏移切片把邻点对齐到输出。下面的五点 Stencil 接收形状为 `(h, w)` 的数组，返回形状为 `(h - 2, w - 2)` 的内部区域。

```python
from aks import jit

@jit
def laplace(a):
    # 各切片形状相同。对同一个输出位置，分别取中心点的左邻和右邻。
    horizontal = a[1:-1, :-2] + a[1:-1, 2:]
    # 上下偏移行号，列仍与中心点对齐。
    vertical = a[:-2, 1:-1] + a[2:, 1:-1]
    return horizontal + vertical - 4 * a[1:-1, 1:-1]
```

<a id="tiles"></a>

## 3. 块访问与逻辑分块

`load` 和 `store` 使用索引张量执行逐元素访存。`load_block` 和 `store_block` 使用起点偏移与块形状访问矩形区域。例如，`load_block(a, (i, j), (rows, cols))` 从二维缓冲区 `a` 的 `(i, j)` 开始读取形状为 `(rows, cols)` 的张量。`load_block` 对数组范围外的位置返回零，`store_block` 只写入矩形区域与目标数组相交的部分。索引访存通过 `mask` 指定有效位置，并通过 `other` 指定无效读取位置的替代值。

逻辑块的大小可以作为内核参数。普通整数默认值给出确定的大小。`Tile("a", 0)` 将块大小关联到参数 `a` 的第零维，由 ArmKit 选择大小。调用者也可以传入整数。`Tile("a", 1, "reduction")` 表示沿第二维归约的分块。如果块大小随调用变化，可以把网格写成函数 `grid(meta)`。ArmKit 调用这个函数时，`meta` 按内核参数名提供本次使用的值和数组形状。例如 `meta["rows"]` 是每块的行数，`meta["c"].shape` 是整个输出的形状。若参数声明为 `query_rows=Tile("q", 1)` 时，网格函数可用 `meta["query_rows"]` 取得本次调用的块大小。

下面用二维网格计算矩阵乘。输出 `c` 有 29 行、47 列，每个实例写一个最多 16 行、32 列的矩形，因此网格为 `(2, 2)`。第一个坐标选择行块，第二个坐标选择列块。例如坐标 `(1, 0)` 的实例写 `c[16:29, 0:32]`。

```python
import numpy as np
from aks import Buffer, constant_table, jit, load_block, program_id, store_block

@jit
def gemm(a: Buffer, b: Buffer, c: Buffer, rows=16, cols=32, depth=8):
    # 将网格中的块编号换成 c 中的起始行和起始列。
    i = program_id(0) * rows
    j = program_id(1) * cols
    # 构造与输出块同形状的全零初值。
    acc = constant_table((0.0,)).broadcast_to((rows, cols))
    # a.extent(1) 给出输入矩阵第二维的长度，用于计算循环次数。
    for panel in range((a.extent(1) + depth - 1) // depth):
        k = panel * depth
        left = load_block(a, (i, k), (rows, depth))
        right = load_block(b, (k, j), (depth, cols))
        acc = acc + left @ right  # 两个输入块的矩阵乘结果累加到当前输出块
    store_block(c, (i, j), acc)

def grid(meta):
    # 返回行块数和列块数，分别对应 program_id(0) 和 program_id(1)。
    rows, cols = meta["rows"], meta["cols"]
    m, n = meta["c"].shape
    return ((m + rows - 1) // rows, (n + cols - 1) // cols)

a = np.ones((29, 19), dtype="f4")
b = np.ones((19, 47), dtype="f4")
c = np.empty((29, 47), dtype="f4")
with gemm:
    gemm[grid](a, b, c)
```

<a id="control"></a>

## 4. 控制流与函数组合

使用 `for ... in range(...)` 表达有顺序的计算。把本轮得到的值赋给变量，下一轮就能使用更新后的值。对于张量状态，`state.updated(i, value)` 返回第 `i` 个位置已替换的新状态。下面的递推函数直接描述相邻两步的依赖。

```python
from aks import jit

@jit
def low_pass(initial, signal):
    # initial 和 signal 是等长的一维张量。位置 0 保留 initial[0]。
    state = initial
    for i in range(1, signal.shape[0]):
        value = state[i - 1] * 0.75 + signal[i - 1] * 0.25
        state = state.updated(i, value)  # 下一轮从更新后的 state[i] 读取
    return state
```

静态参数是调用内核时给定、对这次调用的所有元素都相同的值。例如，`if causal:` 用一个布尔值决定整个 Attention 内核是否执行因果遮挡。同一张量内各位置需要作不同选择时，使用 `select`，例如 `select(key_index <= query_index, score, lowest)` 为每个分数分别判断对应的键是否可见。多个内核需要共享同一段计算时，可以用 `@kernel` 定义辅助函数，在内核中按函数名调用，并显式返回后续计算需要的值。

仓库里的 [Attention 示例](../examples/source_block_attention.py) 中，每个查询块计算一个头的若干行输出。每处理一个键块，`_update_key_block` 更新逐行最大值 `row_max`、未归一化权重之和 `row_sum` 和加权值之和 `output_numerator`。遍历结束后，输出为 `output_numerator / row_sum`。

当 `causal=True` 时，先处理对块内所有查询均可见的完整键块，再处理其余可能可见的键块。后者逐元素判断键是否越界、是否位于查询之后。`mask_scores` 控制求最大值前的分数屏蔽，屏蔽值 `F32_LOWEST` 为 FP32 的最小有限值。`mask_weights` 控制指数计算后是否将无效权重置零。

<a id="calls"></a>

## 5. 调用、复用与部署

### 直接调用

内核通过 `return` 返回张量时，调用者用 `result = center(x)` 接收结果。内核通过 `store` 或 `store_block` 写入缓冲区时，调用者先分配输出数组，再传入内核。例如，第 3 节的 `gemm[grid](a, b, c)` 执行完毕后，矩阵乘的结果就在 `c` 中。

首次调用时，ArmKit 根据数组的形状、数据类型和内核的静态参数等信息选择或编译相应版本。后续调用可以传入新的数组。只要调用条件与已有版本匹配，即可复用编译结果。`with` 用于在一组调用结束后释放内核资源，需要复用同一内核的调用应放在同一个 `with` 块内，或由调用者在使用结束后显式调用 `close()`。

### 用 `prepare()` 重复执行

如果每次使用同一组输入和输出缓冲区，可以用 `prepare(...)` 一次绑定数组并准备工作区。它返回一个调用对象。每次执行该对象时，内核读取已绑定数组的当前内容，复用已准备的资源。下面沿用第 3 节的定义和数组，将末尾的单次调用替换为两次执行。

```python
with gemm:
    with gemm[grid].prepare(a, b, c) as run:
        run()      # a 和 b 的元素均为 1，c 的每个元素为 19。
        a.fill(2)  # 原地更新同一输入缓冲区。
        run()      # 读取更新后的 a，将 38 写入 c 的每个位置。
```

绑定针对具体的数组对象。若把变量 `a` 指向另一数组，已有的 `run()` 仍读取原数组。要使用新数组，可以直接调用内核，也可以用新参数重新 `prepare(...)`。两次执行共用输出 `c`，如需保留第一次的结果，在第二次执行前用 `c.copy()` 保存副本。

### 导出与部署

要在另一个进程中使用编译结果，可将指定输入规格对应的内核导出到目录。下面以第 2 节的 `center` 为例。导出时的数组确定输入规格，加载后由调用者提供实际数据。目标机器需兼容导出代码使用的指令集，加载时无需原始 DSL 函数或编译器。

```python
from pathlib import Path
import numpy as np
from aks import load_function

destination = Path("center_f32")
x = np.zeros((3, 5), dtype="f4")
with center:
    with center.prepare(x) as call:
        call.export(destination)

# 部署端只需导出目录和符合输入规格的新数组。
with load_function(destination) as deployed:
    data = np.arange(15, dtype="f4").reshape(3, 5)
    result = deployed(data)
```

已有的 Python 函数可通过 `jit(function, backend="llvm")` 或 `jit(function, backend="c")` 指定编译后端。Python 工程可按上述方式加载部署包。C++ 工程可在 CMake 中用 `armkit_add_operator` 指定 DSL 源文件、入口函数和参数规格，再将生成的算子目标链接到应用。[Python 导出示例](../examples/source_lifecycle.py) · [C++ 接入示例](../examples/cpp_project)
