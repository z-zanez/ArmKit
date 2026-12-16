#ifndef AKS_LOOP_H
#define AKS_LOOP_H
#include "pool.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct aks_loop aks_loop;
enum { AKS_LOOP_STAGE = 0, AKS_LOOP_BEGIN = 1, AKS_LOOP_END = 2 };
typedef struct {
    aks_task task;
    uint64_t input_count, output_count, stride_count;
    /* Row-major [input_count + output_count][axes], byte deltas per index. */
    const int64_t *deltas;
} aks_loop_task;
typedef struct {
    uint32_t kind, axis;
    uint64_t count;
    int64_t start, step;
    const aks_loop_task *tasks;
    uint64_t task_count;
    uint32_t policy;
} aks_loop_node;

/* Nested BEGIN/END regions repeat ordered stages, without expanding tasks.
 * A BEGIN assigns start+i*step to axis (0 <= i < count). Active axes must be
 * distinct; each pointer is base+sum(deltas[axis]*index[axis]). A nonzero
 * delta may reference only an enclosing active loop. Strides and workspace
 * remain fixed. Zero-trip/empty bodies execute no tasks. Axes <= 64.
 * Creation copies descriptor/pointer/stride/delta arrays and validates nesting,
 * task-count and integer/address arithmetic, NOT allocation bounds or aliasing.
 * Callers prove all accessed tensor bytes remain live and all tasks inside
 * parallel stages are independent. Cross-stage/iteration dependencies and
 * scratch reuse are legal. Library and tensor storage remain caller-owned.
 * Run holds pool and loop ownership for the whole program. Failure/cancellation
 * drains active tasks before return and stops subsequent stages/iterations.
 * Result indices use the expanded sequential stage/task order, not template
 * indices. Replay resets loop state. Fork/reentry/state rules match the pool.
 * Destroy requires external quiescence. No Python callbacks are required. */
int aks_loop_create(const aks_loop_node *, uint64_t, uint32_t axes, aks_loop **);
int aks_pool_run_loop(aks_pool *, aks_loop *, aks_pool_result *);
int aks_loop_destroy(aks_loop *);
/* Bind a serial-only loop as one coarse pool task. No nested submission occurs.
 * The loop/library/tensors must outlive the task, and independent regions need
 * disjoint writes and private scratch. Cancellation is checked between inner
 * tasks. Outer completion/failure indices count regions, not inner tasks.
 * Partially executed regions retain their writes on cancellation or failure. */
int aks_loop_region_task(aks_loop *, aks_task *);

#ifdef __cplusplus
}
#endif
#endif
