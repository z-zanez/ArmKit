#ifndef AKS_GRAPH_H
#define AKS_GRAPH_H
#include "pool.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct aks_graph aks_graph;
typedef struct {
    const aks_task *tasks;
    uint64_t count;
    const uint64_t *dependencies;
    uint64_t dependency_count;
} aks_graph_node;

/* Prepare a DAG of task groups. A group becomes ready after ALL predecessor
 * groups complete. Its tasks must be independent. Empty groups forward their
 * dependencies. Preparation copies descriptors/edges, not libraries or buffers.
 * Parallel branches use OpenMP task dependencies on the configured NUMA domain.
 * Independent grid ranges use static work ownership.
 * Runs serialize on both graph and pool. Failures/cancellation stop new work;
 * running tasks drain, successful writes remain. Result indices flatten nodes
 * in declaration order. No API is usable after fork. Destroy requires external
 * quiescence; descriptors' libraries/buffers must remain alive for every run. */
int aks_graph_create(const aks_graph_node *, uint64_t, aks_graph **);
int aks_pool_run_graph(aks_pool *, aks_graph *, aks_pool_result *);
int aks_graph_destroy(aks_graph *);

/* One program's descriptors. Byte steps select program-private output/scratch
 * storage; coordinate_axis >= 0 substitutes a native-owned INT32 grid index.
 * The caller proves cross-program independence and retains all source buffers,
 * functions and stride arrays. Creation copies pointer wiring and dependencies.
 * Creation retains only the template. Execution retains at most one active
 * program slot per pool worker, with reusable pointer/dependency storage.
 * Independent stages remain ready-scheduled, not serialized into a program.
 * Result indices are logical program-major stage indices, not slot indices.
 * Output/workspace allocations are still the caller's whole-grid buffers. */
typedef struct {
    uint64_t byte_step;
    int32_t coordinate_axis;
} aks_grid_pointer;
typedef struct {
    aks_task task;
    const aks_grid_pointer *inputs;
    uint64_t input_count;
    const aks_grid_pointer *outputs;
    uint64_t output_count;
    uint64_t workspace_step;
    const uint64_t *dependencies;
    uint64_t dependency_count;
} aks_grid_stage;
int aks_grid_create(const aks_grid_stage *, uint64_t, const uint64_t *, uint32_t, aks_graph **);
/* Reuse a grid template with invocation-local pointer bases and strides. Tasks
 * have the original stage arities/functions; steps and dependencies stay fixed.
 * Bind, run and clear share graph/pool ownership. After an accepted binding,
 * all caller pointers are cleared, including failure/cancellation paths. Only
 * another bound invocation may replay it. Rejected bindings leave it unchanged.
 * Caller buffers/strides need remain live only until this call returns. */
int aks_pool_run_grid_bound(aks_pool *, aks_graph *, const aks_task *, uint64_t, aks_pool_result *);

#ifdef __cplusplus
}
#endif
#endif
