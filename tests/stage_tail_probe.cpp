#include "pool.h"
#include <atomic>
#include <cstdio>
#include <sched.h>
#include <stdexcept>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

static void check(bool value) { if (!value) throw std::runtime_error("stage tail contract"); }
struct State {
    int values[4] = {}, sum = 0, visits = 0, fail = 0;
    int64_t tail_tid = 0, caller_tid = 0;
    bool second = false;
    std::atomic<bool> entered{false}, release{false};
};
static int root(void **inputs, void **outputs, const int64_t *, void *) {
    *static_cast<int *>(outputs[0]) = *static_cast<int *>(inputs[0]);
    return 0;
}
static int tail(void **inputs, void **, const int64_t *, void *) {
    auto &s = *static_cast<State *>(inputs[0]);
    const auto tid = syscall(SYS_gettid);
    if (s.second && s.tail_tid != tid) return 72;
    s.tail_tid = tid;
    s.second = true;
    s.sum = 0;
    for (int value : s.values) s.sum += value;
    ++s.visits;
    return s.fail;
}
static int caller(void **inputs, void **, const int64_t *, void *) {
    auto &s = *static_cast<State *>(inputs[0]);
    return syscall(SYS_gettid) == s.caller_tid ? 0 : 73;
}
static int block(void **inputs, void **, const int64_t *, void *) {
    auto &s = *static_cast<State *>(inputs[0]);
    s.entered = true;
    while (!s.release.load()) std::this_thread::yield();
    ++s.visits;
    return 0;
}
int main() {
    try {
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        check(sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
        std::vector<int32_t> cpus;
        for (int i = 0; i < CPU_SETSIZE && cpus.size() < 4; ++i)
            if (CPU_ISSET(i, &allowed)) cpus.push_back(i);
        check(cpus.size() == 4);
        aks_pool_config config{AKS_POOL_ABI, 4, cpus.data(), 0, 0};
        aks_pool *pool = nullptr;
        check(aks_pool_create(&config, &pool) == 0);
        State s;
        int value = 7;
        void *root_in[] = {&value}, *state_in[] = {&s}, *outputs[4][1];
        aks_task roots[4];
        for (int i = 0; i < 4; ++i) {
            outputs[i][0] = &s.values[i];
            roots[i] = {root, root_in, outputs[i], nullptr, nullptr};
        }
        aks_task t{tail, state_in, nullptr, nullptr, nullptr};
        aks_task c{caller, state_in, nullptr, nullptr, nullptr};
        aks_task b{block, state_in, nullptr, nullptr, nullptr};
        aks_stage stages[] = {{roots, 4, AKS_POOL_STATIC}, {nullptr, 0, AKS_POOL_CALLER},
            {&t, 1, AKS_POOL_DYNAMIC}, {nullptr, 0, AKS_POOL_STATIC},
            {&t, 1, AKS_POOL_DYNAMIC}, {&c, 1, AKS_POOL_CALLER}};
        aks_pool_result result;
        s.caller_tid = syscall(SYS_gettid);
        for (int iteration = 0; iteration < 20; ++iteration) {
            s.second = false;
            s.visits = 0;
            check(aks_pool_run_stages(pool, stages, 6, &result) == 0);
            check(result.completed == 7 && s.sum == 28 && s.visits == 2);
        }
        s.second = false;
        s.visits = 0;
        s.fail = 41;
        check(aks_pool_run_stages(pool, stages, 6, &result) == AKS_POOL_TASK_FAILED);
        check(result.completed == 4 && result.failed_task == 4 && result.task_status == 41 && s.visits == 1);
        s.fail = 0;
        s.second = false;
        stages[2].tasks = &b;
        s.visits = 0;
        std::thread cancel([&] {
            while (!s.entered.load()) std::this_thread::yield();
            check(aks_pool_cancel(pool) == 1);
            s.release = true;
        });
        const auto status = aks_pool_run_stages(pool, stages, 6, &result);
        cancel.join();
        check(status == AKS_POOL_CANCELLED && result.completed == 5 && s.visits == 1);
        stages[2].tasks = &t;
        s.second = false;
        check(aks_pool_run_stages(pool, stages, 6, &result) == 0 && result.completed == 7);
        check(aks_pool_destroy(pool) == 0);
        std::puts("STAGE_TAIL_PROBE_PASS visibility empty chain caller failure cancellation replay");
    } catch (const std::exception &e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
