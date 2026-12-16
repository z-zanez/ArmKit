#ifndef AKS_POOL_H
#define AKS_POOL_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define AKS_POOL_ABI 1
#define AKS_POOL_STATIC_PARTICIPANT_SUPPORTED 1
typedef struct aks_pool aks_pool;
typedef int (*aks_task_fn)(void **, void **, const int64_t *, void *);
typedef struct {
    aks_task_fn function;
    void **inputs;
    void **outputs;
    const int64_t *strides;
    void *workspace;
} aks_task;
typedef struct {
    uint32_t abi, workers;
    const int32_t *cpus;
    uint32_t sve_bytes, sme_bytes;
} aks_pool_config;
typedef struct {
    uint64_t completed, failed_task;
    int32_t task_status;
} aks_pool_result;
typedef struct {
    int64_t tid;
    int32_t cpu;
    uint32_t sve_bytes, sme_bytes;
} aks_worker_info;
enum {
    AKS_POOL_OK = 0, AKS_POOL_INVALID = 1, AKS_POOL_WORKER_INIT = 2,
    AKS_POOL_TASK_FAILED = 3, AKS_POOL_CANCELLED = 4, AKS_POOL_INTERNAL = 5,
    AKS_POOL_REENTRANT = 6, AKS_POOL_FORKED = 7, AKS_POOL_CALLER_STATE = 8
};
enum { AKS_POOL_STATIC = 0, AKS_POOL_DYNAMIC = 1, AKS_POOL_CALLER = 2,
       AKS_POOL_STATIC_COMPANION = 3, AKS_POOL_STATIC_PARTICIPANT = 4,
       AKS_POOL_AUTO_SERIAL = 5 };

typedef struct {
    const aks_task *tasks;
    uint64_t count;
    uint32_t policy;
} aks_stage;

/* Each worker is pinned to cpus[worker], within the creator's allowed CPU set.
 * Nonzero vector lengths are configured and verified on every worker.
 * Run calls from external threads serialize. STATIC/DYNAMIC tasks must be independent;
 * all descriptors, libraries and buffers remain live until run returns. Every
 * started task finishes before return, even after cancellation/failure. Partial
 * writes are not rolled back. completed counts successful task calls only.
 * Cancel affects the active run only (1 accepted, 0 idle, negative error).
 * Context creation inside an executing task is rejected. OpenMP owns the threads.
 * No API is usable after fork; recreate in the child. Destroy requires external
 * quiescence and must not be called from a pool worker. No Python is required.
 * CALLER executes tasks serially on the submitting thread without waking workers.
 * CALLER visits task indices in increasing order and permits tensor dependencies
 * and shared scratch between tasks. Failure stops later tasks; cancellation is
 * checked between task calls. An already started call finishes before return.
 * Its affinity is temporarily restricted to the intersection of its current
 * mask and the pool CPUs; an empty intersection is rejected, never broadened.
 * Required vector lengths are installed for the call and prior lengths/flags
 * and affinity restored before returning. Caller-state setup/restore failure
 * returns AKS_POOL_CALLER_STATE; result still reports any completed writes.
 * Tasks must not change thread affinity or vector-length state themselves. */
/* Capability query for compiler-owned uniform static participation. Older
 * runtimes lack this symbol; callers must retain their original policy. */
int aks_pool_has_static_participant(void);
int aks_pool_create(const aks_pool_config *, aks_pool **);
/* A view uses the first workers of an existing pool without creating threads.
 * Views share submission serialization, cancellation and tracing with their root.
 * Destroying a view leaves the root live. Destroying the root closes its execution context
 * and invalidates all views, whose handles may still be safely destroyed later.
 * Creation/execution after root destruction returns INVALID. As with pool
 * destruction, handle destruction requires external quiescence. */
int aks_pool_view_create(aks_pool *, uint32_t workers, aks_pool **);
/* A lease is a view with its own cancellation domain. Cancelling it affects
 * only a currently active submission from that lease or one of its views.
 * Queued submissions are not cancelled. Ordinary root cancellation and shared
 * tracing retain their existing meaning; views of a lease inherit its domain.
 * No extra threads are created. Destruction/lifetime rules are those of views. */
int aks_pool_lease_create(aks_pool *, uint32_t workers, aks_pool **);
int aks_pool_run(aks_pool *, const aks_task *, uint64_t, uint32_t, aks_pool_result *);
/* STATIC_COMPANION requires at least two independent tasks. All but the last
 * task use STATIC worker ownership; the last runs on the submitting caller
 * concurrently. Both finish before any subsequent stage. Caller state is
 * restricted/restored exactly as for CALLER, without adding CPU affinity.
 * This policy is compiler-owned, not a Python policy option. */
/* STATIC_PARTICIPANT requires at least two workers and a positive task
 * count divisible by workers. The caller runs the last ordinary partition on
 * that worker's CPU, with all other task/CPU ownership unchanged. If the caller
 * mask excludes that CPU, execution falls back to the complete static team.
 * Caller state restoration, drainage and cancellation follow CALLER rules. */
/* Stages execute in order with a completion barrier between stages. One
 * submission holds the pool gate throughout; cancellation covers the whole
 * plan, including barriers. Parallel-stage tasks must be independent; CALLER
 * stages may contain ordered dependencies. All stages are validated before any
 * execution. Failure/cancellation prevents subsequent stages from starting.
 * Result indices refer to the flattened task order; completed is cumulative.
 * Caller affinity/vector state is scoped once across all nonempty CALLER stages.
 * Descriptor/buffer lifetimes and partial-write rules are the same as run. */
int aks_pool_run_stages(aks_pool *, const aks_stage *, uint64_t, aks_pool_result *);
int aks_pool_cancel(aks_pool *);
int aks_pool_worker(aks_pool *, uint32_t, aks_worker_info *);
int aks_pool_destroy(aks_pool *);

typedef struct {
    uint64_t submission, task, started_ns, finished_ns;
    int64_t tid;
    int32_t cpu, status;
} aks_pool_trace_record;
typedef struct {
    uint64_t count, dropped, submissions, started_ns, finished_ns;
} aks_pool_trace_summary;
/* Optional bounded instrumentation. Begin/end serialize with submissions and
 * must be paired on the same external thread. One capture per pool; end drains
 * active work, copies records into a capacity-sized caller array and disables
 * recording. Includes all submitters during the capture, not just its owner.
 * Records are dispatch tasks (nested serial regions are one task), using
 * CLOCK_MONOTONIC. Unstarted/cancelled tasks have no fabricated slice.
 * Timers and an atomic reservation add overhead only while capture is enabled.
 * Destroy must not run during capture. Existing task/config ABI is unchanged. */
int aks_pool_trace_begin(aks_pool *, uint64_t capacity);
int aks_pool_trace_end(aks_pool *, aks_pool_trace_record *, uint64_t capacity,
                       aks_pool_trace_summary *);

#ifdef __cplusplus
}
#endif
#endif
