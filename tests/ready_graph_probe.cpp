#include "graph.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <sched.h>
#include <vector>

struct state {
    std::array<int, 256> first{}, second{};
    int seed = 0;
};
struct item { state *shared; int index, phase; };
static int execute(void **, void **, const int64_t *, void *workspace) {
    const auto &x = *static_cast<item *>(workspace);
    auto &s = *x.shared;
    if (!x.phase) s.first[x.index] = s.seed + x.index;
    else {
        for (size_t i = 0; i < s.first.size(); ++i)
            if (s.first[i] != s.seed + static_cast<int>(i)) return 93;
        if (x.phase == 1) s.second[x.index] = 3 * s.first[x.index];
        else for (size_t i = 0; i < s.second.size(); ++i)
            if (s.second[i] != 3 * (s.seed + static_cast<int>(i))) return 94;
    }
    return 0;
}
int main() {
    const int bits = 8192;
    auto *mask = CPU_ALLOC(bits);
    if (!mask) return 1;
    const auto bytes = CPU_ALLOC_SIZE(bits);
    CPU_ZERO_S(bytes, mask);
    if (sched_getaffinity(0, bytes, mask)) return 2;
    std::vector<int32_t> cpus;
    for (int i = 0; i < bits && cpus.size() < 32; ++i)
        if (CPU_ISSET_S(i, bytes, mask)) cpus.push_back(i);
    CPU_FREE(mask);
    if (cpus.size() < 2) return 3;
    state shared;
    std::array<item, 513> items;
    std::array<aks_task, 513> tasks;
    for (size_t i = 0; i < items.size(); ++i) {
        items[i] = {&shared, static_cast<int>(i % 256), i < 256 ? 0 : i < 512 ? 1 : 2};
        tasks[i] = {execute, nullptr, nullptr, nullptr, &items[i]};
    }
    const uint64_t roots[] = {0, 1, 2, 3}, middle[] = {5, 6, 7, 8}, empty[] = {4};
    std::array<aks_graph_node, 10> nodes;
    for (size_t i = 0; i < 4; ++i) {
        nodes[i] = {tasks.data() + 64 * i, 64, nullptr, 0};
        nodes[i + 5] = {tasks.data() + 256 + 64 * i, 64, empty, 1};
    }
    nodes[4] = {nullptr, 0, roots, 4};
    nodes[9] = {tasks.data() + 512, 1, middle, 4};
    aks_pool *root = nullptr, *pool = nullptr;
    aks_graph *graph = nullptr;
    if (aks_graph_create(nodes.data(), nodes.size(), &graph)) return 4;
    aks_pool_config config{AKS_POOL_ABI, static_cast<uint32_t>(cpus.size()), cpus.data(), 0, 0};
    if (aks_pool_create(&config, &root)) return 4;
    for (uint32_t workers: {1u, 2u, 3u, 4u, 5u, 8u, 9u, 16u, 17u, 32u, 3u, 1u, 32u}) {
        if (workers > cpus.size()) continue;
        if (aks_pool_view_create(root, workers, &pool)) return 4;
        for (int iteration = 0; iteration < 80; ++iteration) {
            shared.seed = iteration * 1024 + 7;
            shared.first.fill(-1);
            shared.second.fill(-1);
            aks_pool_result result{};
            const aks_stage stages[] = {{tasks.data(), 256, AKS_POOL_STATIC},
                {tasks.data() + 256, 256, AKS_POOL_DYNAMIC}, {tasks.data() + 512, 1, AKS_POOL_STATIC}};
            const int status = iteration % 2 ? aks_pool_run_graph(pool, graph, &result)
                                            : aks_pool_run_stages(pool, stages, 3, &result);
            if (status || result.completed != tasks.size()) return 5;
            for (size_t i = 0; i < shared.second.size(); ++i)
                if (shared.second[i] != 3 * (shared.seed + static_cast<int>(i))) return 6;
        }
        if (aks_pool_destroy(pool)) return 7;
    }
    if (aks_graph_destroy(graph) || aks_pool_destroy(root)) return 7;
    std::puts("READY_GRAPH_PROBE_PASS publication empty-fanin dependency-visibility replay worker-budget-transitions");
}
