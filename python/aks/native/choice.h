#ifndef AKS_NATIVE_CHOICE_H
#define AKS_NATIVE_CHOICE_H
#include "deployment.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct aks_native_choice aks_native_choice;
typedef struct aks_choice_prepared aks_choice_prepared;
typedef struct {
    uint32_t abi, branches, inputs, outputs, workers;
    uint64_t workspace_bytes;
} aks_choice_contract;

/* An immutable choice owns one pool. Branches borrow worker-budget views.
 * Only descriptor metadata selects a branch; there is no runtime profiling.
 * Open authenticates every branch, including those not selected by prepare.
 * Allocations and this library must remain live until their handles close.
 * All prepared calls share one execution gate. Concurrent replay returns BUSY;
 * cancel targets only the active call. Release/close require external quiescence.
 * Descriptor arrays are copied at prepare. Changing layouts requires re-prepare,
 * while input values can change between calls. All handles reject use after fork.
 */
int aks_choice_get_contract(aks_choice_contract *);
int aks_choice_get_tensor(uint32_t output, uint32_t index, aks_tensor_contract *);
int aks_choice_open(const char *root, const int32_t *cpus, uint32_t count,
                    aks_native_choice **, char *error, size_t capacity);
/* Serial stride-selected plans for application-owned threads. */
int aks_choice_open_host(const char *root, aks_native_choice **, char *error, size_t capacity);
int aks_choice_host_worker_check(aks_native_choice *, char *error, size_t capacity);
/* Borrow the selected binding for the native host phase/worker/rebind API.
 * Its lifetime ends with aks_choice_release. Do not release it separately. */
int aks_choice_host_binding(aks_choice_prepared *, aks_native_prepared **);
int aks_choice_prepare(aks_native_choice *, const aks_buffer *inputs, uint32_t input_count,
                       const aks_buffer *outputs, uint32_t output_count,
                       void *workspace, uint64_t workspace_bytes, aks_choice_prepared **,
                       char *error, size_t capacity);
int aks_choice_selected(aks_choice_prepared *, uint32_t *);
int aks_choice_replay(aks_choice_prepared *, aks_pool_result *, char *error, size_t capacity);
int aks_choice_release(aks_choice_prepared *);
int aks_choice_cancel(aks_native_choice *);
int aks_choice_close(aks_native_choice *);
#ifdef __cplusplus
}
#endif
#endif
