#include "graph.h"
#include "loop.h"
#include <stdint.h>
#include <time.h>

struct aks_timing_result {
    uint64_t elapsed_ns;
    uint64_t completed;
    int32_t status;
    aks_pool_result pool;
};

using pool_run_fn = int (*)(aks_pool *, const aks_task *, uint64_t,
                            uint32_t, aks_pool_result *);

static bool now(uint64_t &value) {
    timespec stamp;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &stamp)) return false;
    value = uint64_t(stamp.tv_sec) * 1000000000ULL + uint64_t(stamp.tv_nsec);
    return true;
}

// The caller owns buffers and lifetime guards across the entire timed batch.
extern "C" int aks_time_serial(const aks_task *task, uint64_t repetitions,
                                aks_timing_result *result) {
    if (!task || !task->function || !result || !repetitions) return 1;
    *result = {};
    uint64_t begin, end;
    if (!now(begin)) return 2;
    for (uint64_t i = 0; i < repetitions; ++i) {
        result->status = task->function(task->inputs, task->outputs,
                                        task->strides, task->workspace);
        if (result->status) break;
        ++result->completed;
    }
    if (!now(end) || end <= begin) return 2;
    result->elapsed_ns = end - begin;
    return 0;
}

extern "C" int aks_time_pool(pool_run_fn run, aks_pool *pool,
                              const aks_task *tasks, uint64_t count,
                              uint32_t policy, uint64_t repetitions,
                              aks_timing_result *result) {
    if (!run || !pool || (count && !tasks) || !result || !repetitions) return 1;
    *result = {};
    uint64_t begin, end;
    if (!now(begin)) return 2;
    for (uint64_t i = 0; i < repetitions; ++i) {
        result->status = run(pool, tasks, count, policy, &result->pool);
        if (result->status) break;
        if (result->pool.completed != count) return 3;
        ++result->completed;
    }
    if (!now(end) || end <= begin) return 2;
    result->elapsed_ns = end - begin;
    return 0;
}

using stages_run_fn = int (*)(aks_pool *, const aks_stage *, uint64_t, aks_pool_result *);

extern "C" int aks_time_stages(stages_run_fn run, aks_pool *pool,
                                const aks_stage *stages, uint64_t count,
                                uint64_t repetitions, aks_timing_result *result) {
    if (!run || !pool || (count && !stages) || !result || !repetitions) return 1;
    uint64_t tasks = 0;
    for (uint64_t s = 0; s < count; ++s) {
        if (UINT64_MAX - tasks < stages[s].count) return 1;
        tasks += stages[s].count;
    }
    *result = {};
    uint64_t begin, end;
    if (!now(begin)) return 2;
    for (uint64_t i = 0; i < repetitions; ++i) {
        result->status = run(pool, stages, count, &result->pool);
        if (result->status) break;
        if (result->pool.completed != tasks) return 3;
        ++result->completed;
    }
    if (!now(end) || end <= begin) return 2;
    result->elapsed_ns = end - begin;
    return 0;
}

using graph_run_fn = int (*)(aks_pool *, aks_graph *, aks_pool_result *);

extern "C" int aks_time_graph(graph_run_fn run, aks_pool *pool, aks_graph *graph,
                               uint64_t tasks, uint64_t repetitions,
                               aks_timing_result *result) {
    if (!run || !pool || !graph || !result || !repetitions) return 1;
    *result = {};
    uint64_t begin, end;
    if (!now(begin)) return 2;
    for (uint64_t i = 0; i < repetitions; ++i) {
        result->status = run(pool, graph, &result->pool);
        if (result->status) break;
        if (result->pool.completed != tasks) return 3;
        ++result->completed;
    }
    if (!now(end) || end <= begin) return 2;
    result->elapsed_ns = end - begin;
    return 0;
}

using loop_run_fn = int (*)(aks_pool *, aks_loop *, aks_pool_result *);

extern "C" int aks_time_loop(loop_run_fn run, aks_pool *pool, aks_loop *loop,
                              uint64_t tasks, uint64_t repetitions,
                              aks_timing_result *result) {
    if (!run || !pool || !loop || !result || !repetitions) return 1;
    *result = {};
    uint64_t begin, end;
    if (!now(begin)) return 2;
    for (uint64_t i = 0; i < repetitions; ++i) {
        result->status = run(pool, loop, &result->pool);
        if (result->status) break;
        if (result->pool.completed != tasks) return 3;
        ++result->completed;
    }
    if (!now(end) || end <= begin) return 2;
    result->elapsed_ns = end - begin;
    return 0;
}
