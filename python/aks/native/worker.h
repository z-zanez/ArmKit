#ifndef ARMKIT_WORKER_H
#define ARMKIT_WORKER_H
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __cplusplus
extern "C" {
#endif

/* Each team member calls once with its own lane and the same team width.
 * Input and output slots, target state and scratch size are described by
 * worker.json. Pass the same aligned workspace base to every lane, with
 * workers * workspace_bytes_per_worker bytes allocated for the team.
 * Supply input strides in elements, in slot and axis order.
 * When output_strides is true, append strides for each output's program_shape
 * only. The wrapper advances each output by program_stride_bytes per program
 * in row-major grid order. The caller must supply disjoint writable blocks
 * and valid storage for all reached addresses (including negative strides).
 * Storage
 * and metadata must remain valid for the whole team, including the join.
 * The worker neither creates threads nor changes the caller's affinity.
 */
int armkit_run_worker(void **inputs, void **outputs, const int64_t *strides,
                      void *workspace, uint32_t lane, uint32_t workers);

/* Execute the host's half-open interval of flattened grid IDs.
 * Provide one private workspace of workspace_bytes_per_worker bytes.
 * An empty interval within the grid needs no buffers. */
int armkit_run_range(void **inputs, void **outputs, const int64_t *strides,
                     void *workspace, uint64_t begin, uint64_t end);

/* Standalone source-level launcher. Existing teams call run_worker directly.
 * A build without OpenMP executes the same binary on the calling thread. */
static inline int armkit_run(void **inputs, void **outputs, const int64_t *strides,
                             void *workspace, int workers) {
    if (workers <= 0) return -1;
#ifdef _OPENMP
    int status = 0;
    #pragma omp parallel num_threads(workers) firstprivate(inputs, outputs, strides, workspace)
    {
        int local = armkit_run_worker(inputs, outputs, strides, workspace,
                                     omp_get_thread_num(), omp_get_num_threads());
        if (local) {
            #pragma omp critical(armkit_worker_status)
            {
                if (!status) status = local;
            }
        }
    }
    return status;
#else
    return armkit_run_worker(inputs, outputs, strides, workspace, 0, 1);
#endif
}

#ifdef __cplusplus
}
#endif
#endif
