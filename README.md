# ArmKit

[Chinese edition](README.zh-CN.md) · [Programming guide](docs/kernel-tutorial.md) · [Examples](examples)

ArmKit is a kernel programming language and compiler for the LX2 many-core Arm processor. Developers describe computations with tiles, indices, and loops. ArmKit compiles them into native AArch64 kernels that applications can call directly. The compiler uses data dependencies to select SME matrix and SVE vector instructions, reuse operands, and distribute independent outputs across cores.

## Coming soon

- Apple M4 support

## Getting started

Run the following commands from the repository root on an LX2 system running Linux. Installation requires Python 3.10 or later. Compiling a kernel requires Clang with support for the target Arm instructions. ArmKit uses `clang` on your path by default. Set `AKS_CC` to select another compatible compiler.

```sh
python -m pip install .
python -m aks target
python examples/source_block_matmul.py
```

The second command reports the processor's instruction set features and vector length. The third compiles and runs a tiled matrix multiplication and checks the result against NumPy. The [programming guide](docs/kernel-tutorial.md) covers kernel definitions, grids, block access, and reductions.

## Writing, calling, and deploying kernels

Define a kernel with `@jit`. For a kernel that writes output tiles, the grid sets the number of program instances. Each instance uses its `program_id` coordinates to determine which inputs to read and which output region to write. The function can express tiling, traversal order, and dependencies between loop iterations. [Matrix multiplication](examples/source_block_matmul.py) · [Attention](examples/source_block_attention.py) · [Stencil](examples/source_stencil.py) · [Recurrence](examples/source_signal_recurrence.py)

- **Call directly.** The first call compiles a version for the input shapes, data types, and static arguments. Later calls can supply new arrays and reuse the compiled version when the signature matches.
- **Repeat on the same buffers.** Use `prepare()` to bind inputs and outputs and set up workspace once. Each execution reads the current contents of the bound arrays. [Invocation and reuse](docs/kernel-tutorial.md#calls)
- **Integrate with an application.** Export a compiled kernel and load it on a compatible target. C++ and Fortran applications can call the native interface or keep an existing OpenMP region and have its threads execute their assigned ranges. [Export and load](examples/source_lifecycle.py) · [CMake integration](examples/cpp_project) · [PyTorch](examples/source_torch.py) · [DLPack](examples/source_dlpack.py)

## From kernel source to machine code

**Kernel source → specialized block graph → tile, storage, and parallel execution plans → C/ACLE or LLVM IR → AArch64 machine code**

| Stage | What the compiler does |
| --- | --- |
| Build the computation graph | Specialize the source for the input signature and static arguments to resolve the grid, tile shapes, and computation bounds. Track block reads and writes, potentially overlapping accesses, and values carried between loop iterations. |
| Plan computation within a tile | Choose physical tiles within the layout constraints of the program, accounting for vector length, ZA register capacity, and private L2 capacity per core. Eligible matrix outer products accumulate in ZA using SME. Vector reductions, conversions, and predicated boundary accesses can use SVE. |
| Plan memory access and parallel work | Choose direct reads, private packing, or shared panels based on where each operand is read and reused. Move invariant preparation out of loops, partition independent outputs, and schedule packing and synchronization for shared panels. |
| Emit machine code | The **C backend** emits C source with loops, address calculations, and Arm ACLE intrinsics for a native compiler. The **LLVM backend** emits LLVM IR with vector operations and target intrinsics. LLVM's AArch64 backend selects instructions, allocates registers, and emits machine code. |

## Performance on LX2

### KernelShift

ArmKit passed numerical checks on all 1,296 input configurations across 79 [KernelShift](https://github.com/cmu-l3/kernel-shift) kernels and outperformed the expert implementations on **1,252 configurations (96.6%)**. The geometric mean throughput ratio was **2.663×**, with a minimum of **0.963×**. We excluded 286 additional configurations that require SME2, which LX2 does not support.

### FP32 matrix multiplication

ArmKit outperforms [KirbyMM](https://github.com/huanglsh/KIRBYMM) on a single core at all 32 square sizes from 64³ to 4032³. The geometric mean speedup is **1.280×**. ArmKit reaches **333.98 GFLOP/s** at 2240³.

![Single-core FP32 GEMM throughput for ArmKit and KirbyMM](docs/assets/gemm.svg)

### Attention forward

On 32 cores in one NUMA domain, dense noncausal Attention reaches **63.42% model FLOP utilization (MFU) in FP32** at sequence length 5376 and **58.59% in BF16** at length 1600. The chart covers 36 lengths from 160 to 6400.

![FP32 and BF16 Attention MFU by sequence length](docs/assets/attention.svg)

### Scientific computing

A throughput ratio of 1× indicates parity with the corresponding native implementation.

**HStencil · FP64 stencils.** Across 14 grids and six stencils, ArmKit delivers **0.955–1.877×** the throughput of the authors' implementation, with a geometric mean of **1.084×**. All 84 configurations exceed 95% of the baseline throughput, and 61 are faster. The 9-point box stencil is faster on all 14 grids.

![HStencil throughput relative to the authors' implementation by grid and stencil](docs/assets/hstencil.svg)

**Matrix-PIC · First-order current deposition.** Across 80 configurations spanning four cell counts, ten particle densities, and two index shuffle patterns, ArmKit delivers **1.051–2.174×** the throughput of the authors' kernel, with a geometric mean of **1.287×**.

![Matrix-PIC relative throughput by cell count and particle density](docs/assets/matrix-pic.svg)

**miniFE · Conjugate gradient.** The [miniFE OpenMP solver](https://github.com/Mantevo/miniFE/tree/c79e0f7f7afdd6c8191936efce7a668316159cc3/openmp-opt) uses ArmKit for sparse matrix-vector multiplication (SpMV) and for updating the search direction, solution, and residual. On the 24³, 32³, and 48³ grids, average iteration time over the full solve improves by factors of **1.188×, 1.232×, and 1.091×** relative to the original solver. Isolated SpMV reaches **1.072×, 1.107×, and 0.981×** the original throughput on the same grids.

![Full miniFE conjugate gradient steps and isolated SpMV relative to official OpenMP throughput](docs/assets/minife.svg)
