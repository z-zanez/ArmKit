#ifndef AKS_DEPLOYMENT_H
#define AKS_DEPLOYMENT_H
#include <stddef.h>
#include <stdint.h>
#include "pool.h"
#ifdef __cplusplus
extern "C" {
#endif
#define AKS_DEPLOYMENT_ABI 1
typedef struct aks_native_operator aks_native_operator;
typedef struct aks_native_prepared aks_native_prepared;
enum { AKS_F32=1, AKS_F64=2, AKS_F16=3, AKS_BF16=4,
       AKS_I8=5, AKS_U8=6, AKS_I32=7, AKS_BOOL=8 };
enum { AKS_NATIVE_OK=0, AKS_NATIVE_INVALID=1, AKS_NATIVE_IO=2,
       AKS_NATIVE_TARGET=3, AKS_NATIVE_EXECUTION=4, AKS_NATIVE_BUSY=5,
       AKS_NATIVE_INTERNAL=6, AKS_NATIVE_FORKED=7 };
typedef struct {
    void *storage;
    uint64_t storage_bytes, byte_offset;
    uint32_t dtype, rank;
    const int64_t *shape, *strides; /* Element strides; NULL means C-contiguous. */
    uint32_t writable;
} aks_buffer;
typedef struct { uint32_t dtype, rank; const int64_t *shape; } aks_tensor_contract;
typedef struct {
    uint32_t abi, inputs, outputs, workers;
    uint64_t workspace_bytes;
} aks_operator_contract;
/* Minimum execution state of a compiled export. Zero vector lengths mean
 * unused, not a wildcard for a nonzero requirement. For a shared worker
 * context, union hardware masks, take the maximum worker budget and require
 * equal nonzero lengths, architecture and runtime/header identities.
 * Querying this record does not start workers. Existing operator ABI is intact. */
#define AKS_EXECUTION_REQUIREMENTS_ABI 1
typedef struct {
    uint32_t abi, size, machine, workers, sve_bytes, sme_bytes;
    uint64_t hwcap, hwcap2;
    char header_sha256[65], runtime_sha256[65];
} aks_execution_requirements;
int aks_native_requirements(aks_execution_requirements *);
/* Opaque pool lease descriptor returned by aks_native_get_pool. Do not edit
 * fields or construct callbacks yourself. Copying this descriptor does not
 * retain its provider; keep the provider live until open_shared returns.
 * Each successful attachment retains the provider until the child closes.
 * Keep both adapter libraries loaded. Different operators share one execution
 * gate (BUSY on contention), not concurrent access to the same worker pool.
 * Cancellation is scoped to the operator that owns the active submission.
 * Matching pool ABI/header, worker count and required vector lengths are checked.
 */
#define AKS_NATIVE_POOL_INTERFACE 1
typedef struct {
    uint32_t abi, size, workers, sve_bytes, sme_bytes;
    char header_sha256[65];
    void *context;
    int (*retain)(void *);
    void (*release)(void *);
    int (*run)(void *, const void *, const aks_stage *, uint64_t, aks_pool_result *, char *, size_t);
    int (*cancel)(void *, const void *);
} aks_native_pool_interface;
/* Additive sequence-capable lease. Obtain from a live owning adapter; do not
 * construct callbacks or library handles. The stage lease retains its ABI-1
 * layout. runtime_library belongs to the provider and stays live through the
 * retained stage lease. Graphs must be constructed by that exact pool runtime;
 * runtime_sha256 is checked against the borrower's exported pool binary.
 * Submission and cancellation share the provider's existing execution gate. */
typedef struct aks_graph_sequence aks_graph_sequence;
#define AKS_NATIVE_EXECUTOR_INTERFACE 1
typedef struct {
    uint32_t abi, size;
    aks_native_pool_interface stages;
    char runtime_sha256[65];
    void *runtime_library;
    int (*run_sequence)(void *, const void *, aks_graph_sequence *, aks_pool_result *, char *, size_t);
} aks_native_executor_interface;
int aks_native_get_executor(aks_native_operator *, uint32_t workers,
                            aks_native_executor_interface *, char *, size_t);
int aks_native_contract(aks_operator_contract *);
int aks_native_tensor_contract(uint32_t output, uint32_t index, aks_tensor_contract *);
/* Load only trusted immutable exports. All files are hashed before dlopen.
 * CPU ids are explicit, distinct, and inside current affinity; count must match
 * workers (zero for serial exports). No compiler, Python or numerical library
 * is invoked. Open/close are setup operations; keep the adapter .so loaded.
 * Buffer storage extents must describe real live allocations. Ownership stays
 * with the caller. Negative/broadcast value-input strides are supported.
 * Reference inputs must be C-contiguous and disjoint from other tensors;
 * modified inputs require writable=1. Read-only references allow writable=0.
 * Writable
 * outputs must be provably element-disjoint; only identical-view pointwise
 * input/output alias is allowed. Overlapping byte spans are conservatively
 * rejected across separate tensors. Workspace is writable, float-aligned,
 * large enough and disjoint from tensor spans. Do not mutate metadata or data
 * concurrently. Run is synchronous; every call includes packing. Concurrent
 * calls on one handle return BUSY. Close requires external quiescence, including
 * cancel calls. Handles cannot be reused after fork. Writes are not rolled back.
 * Errors are NUL-terminated when capacity is nonzero; C++ exceptions never cross
 * this interface. On execution failure, result counts native leaf tasks.
 */
int aks_native_open(const char *root, const int32_t *cpus, uint32_t count,
                    aks_native_operator **out, char *error, size_t capacity);
/* Host-owned teams: open and prepare once, then check each participating
 * thread's target/VL once (repeat after its execution state changes).
 * For each phase, call run_worker once per lane with a common team width
 * of 1 through max(1, contract.workers), disjoint result records, and a
 * host barrier before the next phase. On
 * failure join the whole team before returning; never start a later phase.
 * Calls on other plans sharing writable buffers, release, rebind, and close
 * require external synchronization. A host handle creates no worker threads.
 */
int aks_native_open_host(const char *root, aks_native_operator **out,char *error,size_t capacity);
int aks_native_host_worker_check(aks_native_operator *,char *error,size_t capacity);
int aks_native_host_phases(const aks_native_prepared *, uint32_t *phases);
/* Number of indivisible work items in a bound phase and number of available
 * private slots. Cover the items once in any disjoint half-open ranges. Each
 * concurrent nonempty range owns a distinct slot. Complete a producer phase
 * before consuming or overwriting its storage. Range calls contain no join. */
typedef struct { uint64_t count; uint32_t slots; } aks_phase_extent;
int aks_native_host_extent(const aks_native_prepared *,uint32_t phase,aks_phase_extent *);
int aks_native_host_run_range(const aks_native_prepared *,uint32_t phase,uint32_t slot,
                             uint64_t begin,uint64_t end,aks_pool_result *);
/* Replace addresses while retaining the prepared shapes, element strides,
 * kernel choices and phase partitions. Root order is inputs followed by outputs.
 * Externally quiesce the team first. A rejected change leaves the call usable. */
typedef struct {
    void *storage;
    uint64_t storage_bytes, byte_offset;
    uint32_t writable;
} aks_storage_binding;
int aks_native_host_rebind(aks_native_prepared *,const aks_storage_binding *roots,
                           uint32_t count,void *workspace,uint64_t workspace_bytes,
                           char *error,size_t capacity);
int aks_native_host_run_worker(const aks_native_prepared *,uint32_t phase,
                               uint32_t lane,uint32_t team,aks_pool_result *result);
/* Configure an owning parallel operator with the union of participating
 * exports' requirements. Worker count still equals this export's budget;
 * choose an export with the maximum budget. Required lengths/capabilities
 * cannot be weakened. All workers establish the union before open succeeds.
 * No live pool is reconfigured; shared leases report the established state. */
int aks_native_open_configured(const char *, const int32_t *, uint32_t,
    const aks_execution_requirements *, aks_native_operator **, char *, size_t);
int aks_native_run(aks_native_operator *, const aks_buffer *inputs, uint32_t input_count,
                   const aks_buffer *outputs, uint32_t output_count,
                   void *workspace, uint64_t workspace_bytes, aks_pool_result *,
                   char *error, size_t capacity);
int aks_native_cancel(aks_native_operator *);
int aks_native_close(aks_native_operator *);
/* Only pool-owning parallel operators may provide a pool. Serial operators
 * and attached borrowers cannot provide one. A provider cannot close while
 * children are attached. Pool interface/handle APIs reject use after fork.
 * Attachment checks/hashes every bundle file but creates no extra workers.
 * Control operations and close require external quiescence of their handles.
 */
int aks_native_get_pool(aks_native_operator *, aks_native_pool_interface *, char *, size_t);
/* Borrow the first workers of an owning operator's pool, without new threads.
 * 1 <= workers <= provider contract.workers; the returned interface retains
 * ABI 1 and can be passed to existing open_shared consumers of that budget.
 * Repeated requests reuse a provider-owned view. The raw descriptor does not
 * retain the provider; successful open_shared does. All budgets share one
 * submission gate and token-scoped cancellation. Only the provider owns views;
 * borrowers cannot lend them onward. Control calls require external quiescence.
 * Old adapters without this optional symbol retain their existing APIs.
 */
int aks_native_get_pool_view(aks_native_operator *, uint32_t workers,
                             aks_native_pool_interface *, char *, size_t);
int aks_native_open_shared(const char *root, const aks_native_pool_interface *,
                           aks_native_operator **out, char *error, size_t capacity);
/* Bind fixed buffers once, then replay without rebuilding task descriptors.
 * Preparation validates the same storage/alias contract as run, copies all
 * metadata, and does not execute kernels. Descriptor arrays may then be freed.
 * Actual allocations must remain live and at the same addresses until release;
 * values may change between synchronous calls. Repacking happens every replay.
 * Target state is checked every replay. All prepared calls of one operator
 * share its execution lock; overlapping run/replay/prepare/release returns BUSY.
 * Close returns BUSY while any prepared handle exists. Release/close require
 * external quiescence (no racing users of the handle), including cancel calls.
 * No handle may be used after release or fork. A failed preparation returns
 * NULL and does not retain the owner. These are additive ABI 1 entry points;
 * consumers of older exports must detect their presence with dlsym.
 */
int aks_native_prepare(aks_native_operator *, const aks_buffer *inputs, uint32_t input_count,
                       const aks_buffer *outputs, uint32_t output_count,
                       void *workspace, uint64_t workspace_bytes, aks_native_prepared **,
                       char *error, size_t capacity);
int aks_native_replay(aks_native_prepared *, aks_pool_result *, char *error, size_t capacity);
int aks_native_release(aks_native_prepared *);
#ifdef __cplusplus
}
#endif
#endif
