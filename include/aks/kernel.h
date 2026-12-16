#ifndef AKS_KERNEL_H
#define AKS_KERNEL_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* ABI v3 appends output element strides to the v2 stride array for explicitly
 * strided-output schedules. Output elements must be disjoint; negative strides
 * are relative to logical element zero. Contiguous schedules keep ABI v2.
 * ABI v2: input pointers, output pointers, then concatenated input element
 * strides in manifest order. Shapes and dtypes are in artifact.json. Outputs
 * are writable, contiguous buffers allocated by the caller and disjoint from
 * one another. Only single-output pointwise kernels may overwrite an identical
 * input view; all other input/output overlap is forbidden. Calls
 * are synchronous, allocate no storage, and return zero on success. Workspace
 * is caller-owned, float-aligned, writable and disjoint from all tensor buffers.
 * Every invocation performs any required packing within the native call. */
int aks_kernel(void **inputs, void **outputs, const int64_t *strides, void *workspace);
uint64_t aks_workspace_size(void);
#ifdef __cplusplus
}
#endif
#endif
