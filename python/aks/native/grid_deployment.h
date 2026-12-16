#ifndef AKS_GRID_DEPLOYMENT_H
#define AKS_GRID_DEPLOYMENT_H
#include "deployment.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct aks_source_grid aks_source_grid;
typedef struct aks_source_grid_call aks_source_grid_call;
/* Source grids retain their complete preparation/compute plan. CPU count must
 * equal the exported budget (zero for an empty grid). Outputs are contiguous
 * with grid-prefixed shapes. Value inputs may be strided; reference and
 * preparation-specific contracts are checked before execution. Workspaces
 * remain caller-owned and include all packing on every replay. Buffer metadata
 * is copied by prepare; allocations must outlive the call. One handle rejects
 * concurrent prepare/run/replay/release with BUSY. Close is BUSY while prepared
 * calls exist. Cancellation drains started tasks; writes are not rolled back.
 * Result counts describe scheduler tasks (owner-domain wrappers when used).
 * No operation is valid after fork. Control/close require external quiescence.
 * Open_shared retains a sequence-capable executor lease instead of creating
 * workers. Owning grids may lend their pool to ordinary operators or grids;
 * borrowers cannot lend onward. All attachments share the owner's execution
 * gate and token-scoped cancellation. Keep both adapter libraries loaded. */
int aks_source_grid_contract(aks_operator_contract *);
int aks_source_grid_requirements(aks_execution_requirements *);
int aks_source_grid_tensor_contract(uint32_t output, uint32_t index, aks_tensor_contract *);
int aks_source_grid_open(const char *, const int32_t *, uint32_t,
                         aks_source_grid **, char *, size_t);
/* Existing host team: check target state on each worker, prepare the grid once,
 * then enter each phase from every lane (barrier and error agreement between
 * phases). A completed phase must drain before rebinding/releasing the call.
 * Thread count may be smaller than the compiled worker budget. */
int aks_source_grid_open_host(const char *,aks_source_grid **,char *,size_t);
int aks_source_grid_host_worker_check(aks_source_grid *,char *,size_t);
int aks_source_grid_host_phases(const aks_source_grid_call *,uint32_t *);
int aks_source_grid_host_extent(const aks_source_grid_call *,uint32_t phase,aks_phase_extent *);
int aks_source_grid_host_run_range(aks_source_grid_call *,uint32_t phase,uint32_t slot,
                                  uint64_t begin,uint64_t end,aks_pool_result *);
/* Inputs followed by outputs, at their prepared shapes and strides.
 * A rejected change preserves the complete previous binding. */
int aks_source_grid_host_rebind(aks_source_grid_call *,const aks_storage_binding *,uint32_t,
                                void *,uint64_t,char *,size_t);
int aks_source_grid_host_run_worker(aks_source_grid_call *,uint32_t,uint32_t,uint32_t,aks_pool_result *);
int aks_source_grid_open_configured(const char *, const int32_t *, uint32_t,
    const aks_execution_requirements *, aks_source_grid **, char *, size_t);
int aks_source_grid_open_shared(const char *, const aks_native_executor_interface *,
                                aks_source_grid **, char *, size_t);
int aks_source_grid_get_pool_view(aks_source_grid *, uint32_t workers,
                                  aks_native_pool_interface *, char *, size_t);
int aks_source_grid_get_executor(aks_source_grid *, uint32_t workers,
                                 aks_native_executor_interface *, char *, size_t);
int aks_source_grid_prepare(aks_source_grid *, const aks_buffer *, uint32_t,
    const aks_buffer *, uint32_t, void *, uint64_t, aks_source_grid_call **, char *, size_t);
int aks_source_grid_replay(aks_source_grid_call *, aks_pool_result *, char *, size_t);
int aks_source_grid_run(aks_source_grid *, const aks_buffer *, uint32_t,
    const aks_buffer *, uint32_t, void *, uint64_t, aks_pool_result *, char *, size_t);
int aks_source_grid_release(aks_source_grid_call *);
int aks_source_grid_cancel(aks_source_grid *);
int aks_source_grid_close(aks_source_grid *);
#ifdef __cplusplus
}
#endif
#endif
