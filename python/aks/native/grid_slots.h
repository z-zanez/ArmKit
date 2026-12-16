#ifndef AKS_GRID_SLOTS_H
#define AKS_GRID_SLOTS_H
#include "graph.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Optional extension; graph.h and its original ABI remain unchanged.
 * workspace_step advances by active slot. Pointer coordinate_axis == -2 does
 * the same for intermediates; other pointers retain logical-program indexing.
 * The caller reserves at least slots strides. All stages drain before reuse.
 * Pools larger than slots remain safe and use the ready-stage scheduler. */
int aks_grid_create_slots(const aks_grid_stage *, uint64_t, const uint64_t *, uint32_t,
                          uint64_t slots, aks_graph **);
/* Host team owns all synchronization. Prepare while quiescent, then call once
 * per lane per invocation. Each worker executes a contiguous program range
 * in the validated local dependency order using its own scratch slot. */
int aks_grid_prepare_host(aks_graph *,uint32_t max_workers);
int aks_grid_run_host_worker(aks_graph *,uint32_t lane,uint32_t workers,aks_pool_result *);
typedef int (*aks_grid_partition_fn)(void **, void **, const int64_t *, void *,
                                    uint32_t, uint32_t, int (*)(void *), void *, uint64_t *);
/* Install while quiescent; the caller retains the generated partition library. */
int aks_grid_set_partition(aks_graph *, aks_grid_partition_fn);
#ifdef __cplusplus
}
#endif
#endif
