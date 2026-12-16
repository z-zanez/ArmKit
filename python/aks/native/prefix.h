#ifndef AKS_NATIVE_PREFIX_H
#define AKS_NATIVE_PREFIX_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Optional symbols emitted for serial, coordinate-local SVE kernels.
 * Resolve these once, after validating the artifact's usual target contract.
 * Inputs keep their compiled strides/table domains. Outputs must be disjoint
 * from all inputs and each other. Only [0, count) of each output is written.
 * count must be between zero and aks_prefix_capacity(), inclusive.
 */
typedef int (*aks_prefix_fn)(void **, void **, const int64_t *, void *, int64_t);
typedef int64_t (*aks_prefix_capacity_fn)(void);
typedef struct {
    void **inputs;
    void **outputs;
    const int64_t *strides;
    void *workspace;
    int64_t count;
} aks_prefix_row;
/* Rows execute in order. An invalid row stops the batch; preceding rows are
 * already written. Bind descriptors once and reuse them while addresses live.
 */
typedef int (*aks_prefix_batch_fn)(const aks_prefix_row *, int64_t);
#ifdef __cplusplus
}
#endif
#endif
