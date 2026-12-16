#include "graph.h"
#include <array>
#include <cstdio>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

struct state {
    std::array<int, 64> roots{};
    std::array<int, 8> chain{};
    std::array<int, 2> branches{};
    std::array<long, 8> tids{};
    int seed = 0;
};
struct item { state *data; int phase, index; };
static int work(void **, void **, const int64_t *, void *workspace) {
    const auto &p = *static_cast<item *>(workspace);
    auto &s = *p.data;
    if (p.phase == 0) s.roots[p.index] = s.seed + p.index;
    else if (p.phase == 1) {
        for (int i = 0; i < 64; ++i) if (s.roots[i] != s.seed + i) return 91;
        if (p.index && s.chain[p.index-1] != s.seed + p.index-1) return 92;
        s.chain[p.index] = s.seed + p.index;
        s.tids[p.index] = syscall(SYS_gettid);
    } else if (p.phase == 2) {
        for (int i = 0; i < 8; ++i) if (s.chain[i] != s.seed + i) return 93;
        s.branches[p.index] = s.seed + 100 + p.index;
    } else if (s.branches[0] != s.seed+100 || s.branches[1] != s.seed+101) return 94;
    return 0;
}

int main() {
    constexpr int bits = 8192;
    auto *mask = CPU_ALLOC(bits);
    if (!mask) return 1;
    const auto bytes = CPU_ALLOC_SIZE(bits);
    CPU_ZERO_S(bytes, mask);
    if (sched_getaffinity(0, bytes, mask)) return 2;
    std::vector<int32_t> allowed;
    for (int i = 0; i < bits && allowed.size() < 8; ++i)
        if (CPU_ISSET_S(i, bytes, mask)) allowed.push_back(i);
    CPU_FREE(mask);
    if (allowed.empty()) return 3;
    for (const auto workers : {size_t(1), allowed.size()}) {
        state shared;
        std::array<item, 75> items;
        std::array<aks_task, 75> tasks;
        for (size_t i = 0; i < tasks.size(); ++i) {
            const int phase = i < 64 ? 0 : i < 72 ? 1 : i < 74 ? 2 : 3;
            const int index = static_cast<int>(i - (i < 64 ? 0 : i < 72 ? 64 : i < 74 ? 72 : 74));
            items[i] = {&shared, phase, index};
            tasks[i] = {work, nullptr, nullptr, nullptr, &items[i]};
        }
        // Reverse declaration order keeps logical task indices separate from
        // execution order: root group -> chain -> empty -> fork -> join.
        std::array<aks_graph_node, 13> nodes;
        std::array<std::vector<uint64_t>, 13> parents;
        auto node = [&](size_t order, size_t first, size_t count, std::vector<uint64_t> deps) {
            const size_t slot = 12-order;
            for (auto &d : deps) d = 12-d;
            parents[slot] = deps;
            nodes[slot] = {count ? tasks.data()+first : nullptr, count,
                           parents[slot].data(), parents[slot].size()};
        };
        node(0, 0, 64, {});
        for (size_t i = 1; i <= 8; ++i) node(i, 63+i, 1, {i-1});
        node(9, 0, 0, {8});
        node(10, 72, 1, {9});
        node(11, 73, 1, {9});
        node(12, 74, 1, {10, 11});
        aks_pool *pool = nullptr;
        aks_graph *graph = nullptr;
        aks_pool_config config{AKS_POOL_ABI, static_cast<uint32_t>(workers), allowed.data(), 0, 0};
        if (aks_pool_create(&config, &pool) || aks_graph_create(nodes.data(), nodes.size(), &graph)) return 4;
        for (int step = 0; step < 40; ++step) {
            shared.seed = step*1024;
            shared.roots.fill(-1); shared.chain.fill(-1); shared.branches.fill(-1);
            aks_pool_result result{};
            if (aks_pool_run_graph(pool, graph, &result) || result.completed != tasks.size()) return 5;
            for (auto tid : shared.tids) {
                bool participant = false;
                for (size_t lane = 0; lane < workers; ++lane) {
                    aks_worker_info worker{};
                    if (aks_pool_worker(pool, lane, &worker)) return 6;
                    participant |= tid == worker.tid;
                }
                if (!participant) return 6;
            }
        }
        if (aks_graph_destroy(graph) || aks_pool_destroy(pool)) return 7;
    }
    std::puts("GRAPH_CONTINUATION_PROBE_PASS group-acquire continuation empty fork join reverse replay");
}
