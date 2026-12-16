#include AKS_BOUNDED_SOURCE
#include <cstdio>
#include <stdexcept>

static void require(bool condition) {
    if (!condition) throw std::runtime_error("graph bound invariant");
}
static int increment(void **, void **, const int64_t *, void *data) {
    static_cast<std::atomic<unsigned> *>(data)->fetch_add(1, std::memory_order_relaxed);
    return 0;
}

static void verify_bounds() {
    uint32_t seed = 713;
    auto next = [&] { seed = seed * 1664525U + 1013904223U; return seed; };
    for (unsigned repeat = 0; repeat < 120; ++repeat) {
        constexpr unsigned count = 8;
        bool reachable[count][count]{};
        std::vector<uint64_t> parents[count];
        std::vector<aks_task> tasks[count];
        aks_graph_node nodes[count]{};
        std::atomic<unsigned> calls{0};
        for (unsigned i = 0; i < count; ++i) {
            // Reverse declaration order to require the validated topological order.
            const unsigned node = count - 1 - i;
            tasks[node].resize(next() % 4, {increment, nullptr, nullptr, nullptr, &calls});
            for (unsigned p = 0; p < i; ++p)
                if ((next() >> 16) % 3 == 0) {
                    const unsigned parent = count - 1 - p;
                    parents[node].push_back(parent);
                    reachable[parent][node] = true;
                }
            nodes[node] = {tasks[node].data(), tasks[node].size(), parents[node].data(), parents[node].size()};
        }
        for (unsigned k = 0; k < count; ++k)
            for (unsigned i = 0; i < count; ++i)
                for (unsigned j = 0; j < count; ++j)
                    reachable[i][j] |= reachable[i][k] && reachable[k][j];
        aks_graph *graph = nullptr;
        require(aks_graph_create(nodes, count, &graph) == AKS_POOL_OK);
        unsigned position[count]{};
        for (unsigned k = 0; k < count; ++k) position[graph->order[k]] = k;
        bool branched = false;
        for (unsigned i = 0; i < count; ++i)
            for (unsigned j = i + 1; j < count; ++j) {
                if (reachable[i][j]) require(position[i] < position[j]);
                if (reachable[j][i]) require(position[j] < position[i]);
                branched |= !reachable[i][j] && !reachable[j][i];
            }
        require(branched == !graph->tokens.empty());
        require(aks_graph_destroy(graph) == AKS_POOL_OK);
    }
}

int main() {
    try {
        verify_bounds();
        const int bits = static_cast<int>(sysconf(_SC_NPROCESSORS_CONF));
        cpu_set_t *mask = CPU_ALLOC(bits);
        require(mask != nullptr);
        const auto bytes = CPU_ALLOC_SIZE(bits);
        CPU_ZERO_S(bytes, mask);
        require(!sched_getaffinity(0, bytes, mask));
        std::vector<int32_t> cpus;
        for (int cpu = 0; cpu < bits && cpus.size() < 8; ++cpu)
            if (CPU_ISSET_S(cpu, bytes, mask)) cpus.push_back(cpu);
        CPU_FREE(mask);
        require(cpus.size() == 8);
        aks_pool_config config{AKS_POOL_ABI, 8, cpus.data(), 0, 0};
        aks_pool *pool = nullptr;
        require(aks_pool_create(&config, &pool) == AKS_POOL_OK);
        std::atomic<unsigned> calls{0};
        aks_task tasks[66];
        for (auto &task : tasks) task = {increment, nullptr, nullptr, nullptr, &calls};
        uint64_t parent0 = 0, parent1 = 1;
        aks_graph_node chain_nodes[] = {{tasks, 1, nullptr, 0}, {tasks + 1, 1, &parent0, 1},
                                        {tasks + 2, 1, &parent1, 1}};
        aks_graph_node fork_nodes[] = {{tasks, 1, nullptr, 0}, {tasks + 1, 64, &parent0, 1},
                                       {tasks + 65, 1, &parent1, 1}};
        aks_graph *chain = nullptr, *fork = nullptr;
        require(aks_graph_create(chain_nodes, 3, &chain) == AKS_POOL_OK);
        require(aks_graph_create(fork_nodes, 3, &fork) == AKS_POOL_OK);
        require(chain->tokens.empty() && fork->tokens.empty());
        unsigned expected = 0;
        for (unsigned workers : {1U, 2U, 3U, 5U, 8U}) {
            aks_pool *view = nullptr;
            require(aks_pool_view_create(pool, workers, &view) == AKS_POOL_OK);
            for (unsigned repeat = 0; repeat < 20; ++repeat) {
                aks_pool_result result{};
                require(aks_pool_run_graph(view, chain, &result) == AKS_POOL_OK);
                require(result.completed == 3);
                require(aks_pool_run_graph(view, fork, &result) == AKS_POOL_OK);
                require(result.completed == 66);
                require(aks_pool_run(view, tasks, 66, AKS_POOL_STATIC, &result) == AKS_POOL_OK);
                require(result.completed == 66);
                expected += 135;
                require(calls.load() == expected);
            }
            require(aks_pool_destroy(view) == AKS_POOL_OK);
        }
        require(aks_graph_destroy(chain) == AKS_POOL_OK);
        require(aks_graph_destroy(fork) == AKS_POOL_OK);
        require(aks_pool_destroy(pool) == AKS_POOL_OK);
        std::puts("BOUNDED_GRAPH_PASS 120 antichain checks, 200 graphs, 100 stages, five budgets");
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
