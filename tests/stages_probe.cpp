#include "pool.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <sched.h>
#include <stdexcept>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

static void check(bool ok) { if (!ok) throw std::runtime_error("stage probe failed"); }
struct State {
    std::atomic<int> entered{0}, competitor{0};
    std::atomic<bool> release{false};
};
static int increment(void **, void **outputs, const int64_t *, void *) {
    ++*static_cast<int *>(outputs[0]);
    return 0;
}
static int sum(void **inputs, void **outputs, const int64_t *, void *) {
    auto values = static_cast<int *>(inputs[0]);
    *static_cast<int *>(outputs[0]) = values[0] + values[1];
    return 0;
}
static int fail(void **, void **, const int64_t *, void *) { return 31; }
static int hold(void **inputs, void **outputs, const int64_t *, void *) {
    auto state = static_cast<State *>(inputs[0]);
    ++state->entered;
    while (!state->release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return increment(nullptr, outputs, nullptr, nullptr);
}
static int competitor(void **inputs, void **, const int64_t *, void *) {
    ++static_cast<State *>(inputs[0])->competitor;
    return 0;
}
static int no_interleaving(void **inputs, void **, const int64_t *, void *) {
    return static_cast<State *>(inputs[0])->competitor.load() ? 41 : 0;
}
static int nested(void **inputs, void **, const int64_t *, void *) {
    aks_pool_result result;
    return aks_pool_run_stages(static_cast<aks_pool *>(inputs[0]), nullptr, 0, &result)
        == AKS_POOL_REENTRANT ? 0 : 43;
}
static bool await_entry(State &state) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!state.entered && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
    return state.entered > 0;
}
int main() {
    try {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        check(sched_getaffinity(0, sizeof(mask), &mask) == 0);
        std::vector<int32_t> cpus;
        for (int i = 0; i < CPU_SETSIZE && cpus.size() < 2; ++i)
            if (CPU_ISSET(i, &mask)) cpus.push_back(i);
        check(!cpus.empty());
        aks_pool_config config{AKS_POOL_ABI, static_cast<uint32_t>(cpus.size()), cpus.data(), 0, 0};
        aks_pool *pool = nullptr;
        check(aks_pool_create(&config, &pool) == 0);
        int values[2] = {}, joined = 0, untouched = 0;
        void *outputs[] = {&values[0], &values[1], &joined, &untouched};
        void *sum_inputs[] = {values};
        aks_task tasks[] = {{increment, nullptr, &outputs[0], nullptr, nullptr},
                            {increment, nullptr, &outputs[1], nullptr, nullptr},
                            {sum, sum_inputs, &outputs[2], nullptr, nullptr},
                            {increment, nullptr, &outputs[2], nullptr, nullptr}};
        aks_pool_result result;
        for (uint32_t first = 0; first < 3; ++first) {
            for (uint32_t last = 0; last < 3; ++last) {
                aks_stage stages[] = {{tasks, 2, first}, {nullptr, 0, AKS_POOL_STATIC},
                                      {tasks + 2, 1, last}, {tasks + 3, 1, AKS_POOL_CALLER}};
                for (int i = 0; i < 25; ++i) {
                    values[0] = values[1] = joined = 0;
                    check(aks_pool_run_stages(pool, stages, 4, &result) == 0);
                    check(result.completed == 4 && joined == 3);
                }
            }
        }
        aks_task invalid{nullptr, nullptr, nullptr, nullptr, nullptr};
        aks_stage bad[] = {{tasks, 2, AKS_POOL_DYNAMIC}, {&invalid, 1, AKS_POOL_CALLER}};
        values[0] = values[1] = 0;
        check(aks_pool_run_stages(pool, bad, 2, &result) == AKS_POOL_INVALID && result.completed == 0);
        check(values[0] == 0 && values[1] == 0);
        bad[1] = {tasks, 1, 99};
        check(aks_pool_run_stages(pool, bad, 2, &result) == AKS_POOL_INVALID);
        check(aks_pool_run_stages(pool, nullptr, 1, &result) == AKS_POOL_INVALID);
        check(aks_pool_run_stages(pool, nullptr, 0, &result) == 0 && result.completed == 0);

        for (uint32_t policy = 0; policy < 3; ++policy) {
            aks_task failure{fail, nullptr, nullptr, nullptr, nullptr};
            aks_task later{increment, nullptr, &outputs[3], nullptr, nullptr};
            aks_stage stages[] = {{tasks, 2, AKS_POOL_STATIC}, {&failure, 1, policy}, {&later, 1, AKS_POOL_DYNAMIC}};
            check(aks_pool_run_stages(pool, stages, 3, &result) == AKS_POOL_TASK_FAILED);
            check(result.completed == 2 && result.failed_task == 2 && result.task_status == 31 && untouched == 0);

            State state;
            void *inputs[] = {&state};
            aks_task blocked{hold, inputs, &outputs[0], nullptr, nullptr};
            stages[1] = {&blocked, 1, policy};
            int status = -1;
            std::thread runner([&] { status = aks_pool_run_stages(pool, stages, 3, &result); });
            bool entered = await_entry(state);
            int cancelled = aks_pool_cancel(pool);
            state.release = true;
            runner.join();
            check(entered && cancelled == 1 && status == AKS_POOL_CANCELLED);
            check(result.completed == 3 && untouched == 0 && aks_pool_cancel(pool) == 0);

            void *nested_inputs[] = {pool};
            aks_task recurse{nested, nested_inputs, nullptr, nullptr, nullptr};
            aks_stage recursion{&recurse, 1, policy};
            check(aks_pool_run_stages(pool, &recursion, 1, &result) == 0);

            // Failure/cancellation indices must span previous worker chains
            // and a nonempty CALLER boundary, not restart at the last chain.
            aks_stage regrouped[] = {{tasks, 2, AKS_POOL_STATIC},
                {tasks + 3, 1, AKS_POOL_CALLER}, {tasks, 2, AKS_POOL_DYNAMIC},
                {nullptr, 0, AKS_POOL_CALLER}, {&failure, 1, policy},
                {&later, 1, AKS_POOL_STATIC}};
            for (int repeat = 0; repeat < 20; ++repeat) {
                check(aks_pool_run_stages(pool, regrouped, 6, &result) == AKS_POOL_TASK_FAILED);
                check(result.completed == 5 && result.failed_task == 5 && result.task_status == 31 && untouched == 0);
            }
            State regrouped_state;
            void *regrouped_inputs[] = {&regrouped_state};
            aks_task regrouped_hold{hold, regrouped_inputs, &outputs[0], nullptr, nullptr};
            regrouped[4] = {&regrouped_hold, 1, policy};
            status = -1;
            std::thread regrouped_runner([&] { status = aks_pool_run_stages(pool, regrouped, 6, &result); });
            entered = await_entry(regrouped_state);
            cancelled = aks_pool_cancel(pool);
            regrouped_state.release = true;
            regrouped_runner.join();
            check(entered && cancelled == 1 && status == AKS_POOL_CANCELLED);
            check(result.completed == 6 && untouched == 0 && aks_pool_cancel(pool) == 0);
        }

        State state;
        void *inputs[] = {&state};
        aks_task blocked{hold, inputs, &outputs[0], nullptr, nullptr};
        aks_task verify{no_interleaving, inputs, nullptr, nullptr, nullptr};
        aks_task competing{competitor, inputs, nullptr, nullptr, nullptr};
        aks_stage gated[] = {{&blocked, 1, AKS_POOL_DYNAMIC}, {&verify, 1, AKS_POOL_CALLER}};
        int first_status = -1, second_status = -1;
        aks_pool_result other_result;
        std::thread first([&] { first_status = aks_pool_run_stages(pool, gated, 2, &result); });
        bool entered = await_entry(state);
        std::atomic<bool> attempted{false};
        std::thread second([&] {
            attempted = true;
            second_status = aks_pool_run(pool, &competing, 1, AKS_POOL_STATIC, &other_result);
        });
        while (!attempted) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        bool did_not_run = state.competitor == 0;
        state.release = true;
        first.join(); second.join();
        check(entered && did_not_run && first_status == 0 && second_status == 0 && state.competitor == 1);

        pid_t child = fork(); check(child >= 0);
        if (child == 0) _exit(aks_pool_run_stages(pool, nullptr, 0, &result) == AKS_POOL_FORKED ? 0 : 1);
        int status;
        check(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
        cpu_set_t restored;
        check(sched_getaffinity(0, sizeof(restored), &restored) == 0 && CPU_EQUAL(&mask, &restored));
        check(aks_pool_destroy(pool) == 0);
        std::puts("STAGES_PROBE_PASS barriers policies validation failure cancellation gate nested fork");
    } catch (const std::exception &error) { std::fprintf(stderr, "%s\n", error.what()); return 1; }
}
