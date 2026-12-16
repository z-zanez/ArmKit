#include "graph.h"
#include <atomic>
#include <cstdio>
#include <sched.h>
#include <stdexcept>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

static void check(bool value) { if (!value) throw std::runtime_error("stage chain contract"); }
static int increment(void **, void **outputs, const int64_t *, void *) {
    ++*static_cast<int *>(outputs[0]);
    return 0;
}

struct Context {
    std::atomic<int> *previous, *output;
    uint64_t previous_count;
    const int *round;
    int cpu;
    int64_t tid;
};

static int visit(void **inputs, void **, const int64_t *, void *) {
    const auto &c = *reinterpret_cast<Context *>(inputs);
    if ((c.cpu >= 0 && sched_getcpu() != c.cpu) ||
        (c.tid >= 0 && syscall(SYS_gettid) != c.tid)) return 71;
    for (uint64_t i = 0; i < c.previous_count; ++i)
        if (c.previous[i].load() != *c.round) return 72;
    if (c.output->exchange(*c.round) != *c.round - 1) return 73;
    return 0;
}

static void exercise(const std::vector<int32_t> &cpus, bool mixed) {
    aks_pool *pool = nullptr;
    aks_pool_config config{AKS_POOL_ABI, static_cast<uint32_t>(cpus.size()), cpus.data(), 0, 0};
    check(aks_pool_create(&config, &pool) == 0);
    constexpr uint64_t stages_count = 97;
    std::vector<uint64_t> sizes, offsets{0};
    for (uint64_t s = 0; s < stages_count; ++s) {
        sizes.push_back(s % 7 == 0 ? 0 : s % 5 == 0 ? 1 : cpus.size() + s % 3);
        offsets.push_back(offsets.back() + sizes.back());
    }
    std::vector<std::atomic<int>> values(offsets.back());
    for (auto &v : values) v = 0;
    std::vector<Context> contexts(offsets.back());
    std::vector<aks_task> tasks(offsets.back());
    std::vector<aks_stage> stages;
    int round = 1;
    uint64_t previous = 0, previous_count = 0;
    for (uint64_t s = 0; s < stages_count; ++s) {
        uint32_t policy = mixed && s % 11 == 0 ? AKS_POOL_CALLER : s % 2 ? AKS_POOL_STATIC : AKS_POOL_DYNAMIC;
        uint64_t owner = 0, boundary = sizes[s] / cpus.size() + (sizes[s] % cpus.size() != 0);
        for (uint64_t i = 0; i < sizes[s]; ++i) {
            while (i >= boundary) {
                ++owner;
                boundary += sizes[s] / cpus.size() + (owner < sizes[s] % cpus.size());
            }
            auto index = offsets[s] + i;
            contexts[index] = {values.data() + previous, values.data() + index, previous_count,
                &round, policy == AKS_POOL_STATIC ? cpus[owner] : -1,
                policy == AKS_POOL_CALLER ? syscall(SYS_gettid) : -1};
            tasks[index] = {visit, reinterpret_cast<void **>(&contexts[index]), nullptr, nullptr, nullptr};
        }
        stages.push_back({tasks.data() + offsets[s], sizes[s], policy});
        if (sizes[s]) { previous = offsets[s]; previous_count = sizes[s]; }
    }
    aks_pool_result result;
    int graph_calls = 0;
    for (; round <= 30; ++round) {
        check(aks_pool_run_stages(pool, stages.data(), stages.size(), &result) == 0);
        check(result.completed == tasks.size());
        for (const auto &v : values) check(v == round);
        // Exercise graph and staged submissions on the same pool between runs.
        void *outputs[] = {&graph_calls};
        aks_task task{increment, nullptr, outputs, nullptr, nullptr};
        aks_graph_node node{&task, 1, nullptr, 0};
        aks_graph *graph = nullptr;
        check(aks_graph_create(&node, 1, &graph) == 0);
        check(aks_pool_run_graph(pool, graph, &result) == 0 && result.completed == 1 && graph_calls == round);
        check(aks_graph_destroy(graph) == 0);
    }
    check(aks_pool_destroy(pool) == 0);
}

int main() {
    try {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        check(sched_getaffinity(0, sizeof(mask), &mask) == 0);
        std::vector<int32_t> available;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
            if (CPU_ISSET(cpu, &mask)) available.push_back(cpu);
        for (size_t workers : {1, 2, 4, 16}) {
            if (workers > available.size()) continue;
            std::vector<int32_t> cpus(available.begin(), available.begin() + workers);
            for (bool mixed : {false, true}) exercise(cpus, mixed);
        }
        std::puts("STAGE_CHAIN_PROBE_PASS dependency visibility ownership empty mixed repeated");
    } catch (const std::exception &e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
