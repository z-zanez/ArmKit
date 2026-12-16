#ifndef AKS_KERNEL_H
#define AKS_KERNEL_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* ABI v2: pointers and concatenated input element strides in manifest order.
 * ABI v3: append output element strides after all input strides, in manifest
 * order. The schedule declares strided outputs; v2 keeps contiguous outputs.
 * Shapes/types are fixed. Output views must have disjoint elements, with a
 * signed-64-bit byte span. Negative strides are relative to logical element 0.
 * Workspace is caller-owned, float-aligned, writable and disjoint from tensors.
 * Only single-output pointwise kernels allow identical-view input/output alias.
 * Calls are synchronous and include required packing; zero means success.
 * Native callers must obey manifest feature/vector-length and buffer contracts.
 */
int aks_kernel(void **inputs, void **outputs, const int64_t *strides, void *workspace);
uint64_t aks_workspace_size(void);
#ifdef __cplusplus
}
#endif
#endif
