# ArmKit

[English](README.md) · [编程指南](docs/kernel-tutorial.zh-CN.md) · [示例](examples)

ArmKit 是面向 LX2 众核 Arm 处理器的算子编程语言与编译器。开发者用数据块、索引和循环描述计算，ArmKit 将其编译为可独立调用的 AArch64 原生算子。

## 即将推出

- Apple M4 适配

## 开始使用

在 LX2 上，从仓库根目录执行以下命令。

```sh
python -m pip install .
python -m aks target
python examples/source_block_matmul.py
```

第二条命令显示处理器支持的指令集和向量长度。第三条命令编译并运行一个分块矩阵乘，用 NumPy 核对结果。可以从[编程指南](docs/kernel-tutorial.zh-CN.md)了解如何定义内核、划分网格、访问数据块和表达归约。

## 编写、调用与部署

用 `@jit` 定义内核。对于按块写入输出的程序，网格指定启动多少个程序实例，内核通过 `program_id` 取得坐标，确定要读取的数据和负责写入的区域。

- **直接调用。** 首次调用根据输入形状、类型和静态参数编译。之后可以传入新数组，匹配的调用复用编译结果。
- **固定缓冲区重复执行。** 用 `prepare()` 一次绑定输入输出并准备工作区。每次执行都读取缓冲区的当前内容。[调用与复用](docs/kernel-tutorial.zh-CN.md#calls)
- **接入已有应用。** 可导出编译好的算子，在兼容目标上直接加载。C++ 和 Fortran 应用可通过原生接口调用，也可保留宿主的 OpenMP 并行区，让已有线程分别执行分配到的范围。[导出与加载](examples/source_lifecycle.py) · [CMake 接入](examples/cpp_project) · [PyTorch](examples/source_torch.py) · [DLPack](examples/source_dlpack.py)

## 从内核源码到机器码

**内核源码 → 特化的块级计算图 → 分块、存储与并行计划 → C/ACLE 或 LLVM IR → AArch64 机器码**

| 阶段 | 编译器的工作 |
| --- | --- |
| 构建计算图 | 将输入规格和静态参数代入源码，确定网格、块形状和计算范围。记录块之间的读写关系、可能重叠的访问，以及从一次循环迭代传到下一次的值。 |
| 安排块内计算 | 在程序指定的分块约束内，根据向量长度、ZA 寄存器容量和每核私有 L2 选择物理块。适合的矩阵外积用 SME 在 ZA 中累加，向量归约、类型转换和带掩码的边界访问可使用 SVE。 |
| 安排访存与多核执行 | 根据操作数的访问方式和复用范围选择直接读取、线程内打包或跨线程共享面板。编译器将可复用的准备工作移出循环，划分独立输出，并为共享面板安排打包和同步。 |
| 生成机器码 | **C 后端**生成含循环、地址计算和 Arm ACLE 内建函数的 C 源码，再交给原生编译器。**LLVM 后端**直接生成含向量运算和目标内建函数的 LLVM IR，再由 LLVM 的 AArch64 后端选择指令、分配寄存器并生成机器码。 |

## LX2 上的性能

### KernelShift

在 [KernelShift](https://github.com/cmu-l3/kernel-shift) 的 79 个算子、1,296 组输入配置上，ArmKit 均通过数值校验，在 **1,252 组（96.6%）** 上快于专家实现，逐配置吞吐比的几何平均为 **2.663×**，最低为 **0.963×**。另有 286 组依赖 LX2 不支持的 SME2，未计入统计。

### FP32 矩阵乘

在 64³ 至 4032³ 的 32 个方阵尺寸上，ArmKit 的单核吞吐均高于 [KirbyMM](https://github.com/huanglsh/KIRBYMM)，加速比的几何平均为 **1.280×**。在 2240³ 时，ArmKit 的单核吞吐达到 **333.98 GFLOP/s**。

![ArmKit 与 KirbyMM 的单核 FP32 GEMM 吞吐](docs/assets/gemm.svg)

### Attention 前向

在单个 NUMA 域的 32 个核心上，非因果 Attention 前向计算的 FP32 MFU 在序列长度 5376 时最高达到 **63.42%**，BF16 MFU 在长度 1600 时最高达到 **58.59%**。下图覆盖 160 至 6400 的 36 个序列长度。

![FP32 和 BF16 Attention 的 MFU 随序列长度的变化](docs/assets/attention.svg)

### 科学计算

**Stencil · FP64 邻域计算。** 14 种网格与 6 种邻域组成 84 组配置。ArmKit 的吞吐为 [HStencil](https://doi.org/10.5281/zenodo.15273411) 实现的 **0.955–1.877×**，几何平均为 **1.084×**。全部配置均超过 HStencil 吞吐的 95%，其中 61 组更快。

![不同网格与邻域下 ArmKit 相对 HStencil 的吞吐比](docs/assets/hstencil.svg)

**粒子到网格的加权累加。** 在 4 种单元数、10 种粒子密度和两种索引打乱方式组成的 80 组配置中，ArmKit 的一阶电流沉积吞吐为 [Matrix-PIC](https://github.com/sherry-roar/MatrixPIC_AD) 原实现的 **1.051–2.174×**，几何平均为 **1.287×**。

![Matrix-PIC 在各单元数与粒子密度下的相对吞吐](docs/assets/matrix-pic.svg)

**miniFE · 共轭梯度求解。** [miniFE 的 OpenMP 求解器](https://github.com/Mantevo/miniFE/tree/c79e0f7f7afdd6c8191936efce7a668316159cc3/openmp-opt)使用 ArmKit 执行稀疏矩阵向量乘（SpMV），并更新搜索方向、解向量和残差。在 24³、32³ 和 48³ 网格上，按完整求解的平均每步耗时计算，ArmKit 相对原实现分别加速 **1.188×、1.232× 和 1.091×**。单独测量 SpMV 时，ArmKit 的吞吐分别为原实现的 **1.072×、1.107× 和 0.981×**。

![完整共轭梯度步与单独 SpMV 相对 miniFE OpenMP 实现的吞吐比](docs/assets/minife.svg)
