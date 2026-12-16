#include "pool.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sched.h>
#include <stdexcept>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

static void check(bool condition) { if (!condition) throw std::runtime_error("pool probe assertion failed"); }
struct State { std::atomic<int> entered{0}; std::atomic<bool> release{false}; };
static int count(void **, void **outputs, const int64_t *, void *) {
    auto values = static_cast<int64_t *>(outputs[0]);
    ++values[0]; values[1] = syscall(SYS_gettid); values[2] = sched_getcpu();
    return 0;
}
static int fail(void **, void **, const int64_t *, void *) { return 19; }
static int throws(void **, void **, const int64_t *, void *) { throw std::runtime_error("task"); }
static int hold(void **inputs, void **outputs, const int64_t *strides, void *workspace) {
    auto state = static_cast<State *>(inputs[0]);
    state->entered.fetch_add(1);
    while (!state->release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return count(inputs, outputs, strides, workspace);
}
static int nested(void **inputs, void **, const int64_t *, void *) {
    auto pool = static_cast<aks_pool *>(inputs[0]);
    aks_pool_result result;
    return aks_pool_run(pool, nullptr, 0, AKS_POOL_STATIC, &result) == AKS_POOL_REENTRANT ? 0 : 29;
}
int main() {
    try {
        cpu_set_t allowed;
        CPU_ZERO(&allowed); check(sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
        std::vector<int32_t> cpus;
        for (int i = 0; i < CPU_SETSIZE && cpus.size() < 4; ++i) if (CPU_ISSET(i, &allowed)) cpus.push_back(i);
        check(!cpus.empty());
        aks_pool_config config{AKS_POOL_ABI, static_cast<uint32_t>(cpus.size()), cpus.data(), 0, 0};
        aks_pool *pool = nullptr;
        auto invalid = config; invalid.workers = 0;
        check(aks_pool_create(&invalid, &pool) == AKS_POOL_INVALID && !pool);
        invalid = config; invalid.abi = 99;
        check(aks_pool_create(&invalid, &pool) == AKS_POOL_INVALID && !pool);
        check(aks_pool_create(&config, &pool) == 0);
        std::vector<aks_worker_info> workers(cpus.size());
        for (size_t i = 0; i < workers.size(); ++i) {
            check(aks_pool_worker(pool, i, &workers[i]) == 0);
            check(workers[i].cpu == cpus[i]);
        }
        constexpr size_t size = 4096;
        std::vector<int64_t> values(size * 3, 0);
        std::vector<void *> outputs(size);
        std::vector<aks_task> tasks(size);
        for (size_t i = 0; i < size; ++i) {
            outputs[i] = values.data() + 3 * i;
            tasks[i] = {count, nullptr, &outputs[i], nullptr, nullptr};
        }
        aks_pool_result result;
        for (int rep = 0; rep < 20; ++rep) {
            check(aks_pool_run(pool, tasks.data(), size, rep % 2, &result) == 0);
            check(result.completed == size);
            for (size_t i=0; i<workers.size(); ++i)
                check(aks_pool_worker(pool, i, &workers[i]) == 0 && workers[i].tid > 0);
            for (size_t i = 0; i < size; ++i) {
                check(values[3*i] == rep + 1);
                bool found = false;
                for (const auto &worker : workers)
                    if (values[3*i+1] == worker.tid && values[3*i+2] == worker.cpu) found = true;
                check(found);
            }
        }
        tasks[0].function = fail;
        check(aks_pool_run(pool, tasks.data(), size, AKS_POOL_STATIC, &result) == AKS_POOL_TASK_FAILED);
        check(result.failed_task == 0 && result.task_status == 19 && result.completed < size);
        tasks[0].function = count;
        check(aks_pool_run(pool, tasks.data(), size, AKS_POOL_DYNAMIC, &result) == 0);

        State state; void *inputs[] = {&state};
        for (auto &task : tasks) { task.function = hold; task.inputs = inputs; }
        std::atomic<int> status{-1};
        std::thread submitter([&] { status = aks_pool_run(pool, tasks.data(), size, AKS_POOL_DYNAMIC, &result); });
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!state.entered.load() && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
        bool started = state.entered.load() > 0;
        int cancelled = aks_pool_cancel(pool);
        state.release = true;
        submitter.join();
        check(started && cancelled == 1 && status == AKS_POOL_CANCELLED);
        check(result.completed > 0 && result.completed <= cpus.size());
        check(aks_pool_cancel(pool) == 0);

        void *nested_input[] = {pool};
        aks_task nested_task{nested, nested_input, nullptr, nullptr, nullptr};
        check(aks_pool_run(pool, &nested_task, 1, AKS_POOL_STATIC, &result) == 0);
        check(aks_pool_run(pool, &nested_task, 1, AKS_POOL_CALLER, &result) == 0);
        for (auto &task : tasks) { task.function = count; task.inputs = nullptr; }
        std::fill(values.begin(), values.end(), 0);
        check(aks_pool_run(pool, tasks.data(), size, AKS_POOL_CALLER, &result) == 0);
        check(result.completed == size);
        for (size_t i = 0; i < size; ++i) {
            check(values[3*i] == 1 && values[3*i+1] == syscall(SYS_gettid));
            check(CPU_ISSET(values[3*i+2], &allowed));
        }
        cpu_set_t restored;
        check(sched_getaffinity(0, sizeof(restored), &restored) == 0 && CPU_EQUAL(&allowed, &restored));
        for (auto fn : {fail, throws}) {
            tasks[1].function = fn;
            check(aks_pool_run(pool, tasks.data(), size, AKS_POOL_CALLER, &result) == AKS_POOL_TASK_FAILED);
            check(result.completed == 1 && result.failed_task == 1 && result.task_status != 0);
            check(sched_getaffinity(0, sizeof(restored), &restored) == 0 && CPU_EQUAL(&allowed, &restored));
        }
        state.entered = 0; state.release = false;
        for (auto &task : tasks) { task.function = hold; task.inputs = inputs; }
        std::thread caller([&] { status = aks_pool_run(pool, tasks.data(), size, AKS_POOL_CALLER, &result); });
        deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!state.entered.load() && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
        started = state.entered.load() > 0;
        cancelled = aks_pool_cancel(pool);
        state.release = true; caller.join();
        check(started && cancelled == 1 && status == AKS_POOL_CANCELLED && result.completed == 1);
        check(aks_pool_run(pool, &nested_task, 1, AKS_POOL_DYNAMIC, &result) == 0);
        if (cpus.size() > 1) {
            auto single = config; single.workers = 1;
            aks_pool *one = nullptr;
            check(aks_pool_create(&single, &one) == 0);
            tasks[0].function = count;
            check(aks_pool_run(one, tasks.data(), 1, AKS_POOL_CALLER, &result) == 0);
            check(values[2] == cpus[0]);
            check(sched_getaffinity(0, sizeof(restored), &restored) == 0 && CPU_EQUAL(&allowed, &restored));
            cpu_set_t disjoint; CPU_ZERO(&disjoint); CPU_SET(cpus[1], &disjoint);
            check(sched_setaffinity(0, sizeof(disjoint), &disjoint) == 0);
            int rejected = aks_pool_run(one, tasks.data(), 1, AKS_POOL_CALLER, &result);
            bool unchanged = sched_getaffinity(0, sizeof(restored), &restored) == 0 && CPU_EQUAL(&disjoint, &restored);
            check(sched_setaffinity(0, sizeof(allowed), &allowed) == 0);
            check(rejected == AKS_POOL_CALLER_STATE && result.completed == 0 && unchanged);
            check(aks_pool_destroy(one) == 0);
        }
        pid_t child = fork(); check(child >= 0);
        if (child == 0) {
            bool ok = aks_pool_run(pool, nullptr, 0, AKS_POOL_STATIC, &result) == AKS_POOL_FORKED;
            ok = ok && aks_pool_destroy(pool) == AKS_POOL_FORKED;
            _exit(ok ? 0 : 1);
        }
        int child_status = 0;
        check(waitpid(child, &child_status, 0) == child && WIFEXITED(child_status) && WEXITSTATUS(child_status) == 0);
        check(aks_pool_destroy(pool) == 0);
        for (int rep = 0; rep < 25; ++rep) {
            check(aks_pool_create(&config, &pool) == 0);
            check(aks_pool_run(pool, nullptr, 0, AKS_POOL_STATIC, &result) == 0);
            check(aks_pool_destroy(pool) == 0);
        }
        std::puts("POOL_PROBE_PASS exact-once affinity reuse cancellation failure nested fork lifecycle");
    } catch (const std::exception &error) { std::fprintf(stderr, "%s\n", error.what()); return 1; }
}
