#include AKS_DEMAND_SOURCE
#include <cstdio>
#include <stdexcept>

struct value { std::atomic<unsigned> calls{0}; };
static int increment(void **, void **, const int64_t *, void *data) {
    static_cast<value *>(data)->calls.fetch_add(1, std::memory_order_relaxed);
    return 0;
}
static void require(bool condition) {
    if (!condition) throw std::runtime_error("demand graph invariant");
}

int main() {
    try {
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
        value values[66];
        aks_task tasks[66];
        for (size_t i = 0; i < 66; ++i) tasks[i] = {increment, nullptr, nullptr, nullptr, &values[i]};
        uint64_t parent0 = 0, parent1 = 1;
        aks_graph_node chain_nodes[] = {{tasks, 1, nullptr, 0}, {tasks + 1, 1, &parent0, 1},
                                        {tasks + 2, 1, &parent1, 1}};
        aks_graph_node fork_nodes[] = {{tasks, 1, nullptr, 0}, {tasks + 1, 64, &parent0, 1},
                                       {tasks + 65, 1, &parent1, 1}};
        aks_graph_node empty_nodes[] = {{nullptr, 0, nullptr, 0}, {tasks, 2, &parent0, 1},
                                        {tasks + 2, 1, &parent1, 1}};
        aks_graph *chain = nullptr, *fork = nullptr, *empty = nullptr;
        require(aks_graph_create(chain_nodes, 3, &chain) == AKS_POOL_OK);
        require(aks_graph_create(fork_nodes, 3, &fork) == AKS_POOL_OK);
        require(aks_graph_create(empty_nodes, 3, &empty) == AKS_POOL_OK);
        unsigned expected[66]{};
        for (unsigned repeat = 0; repeat < 100; ++repeat) {
            aks_pool_result result{};
            require(aks_pool_run_graph(pool, chain, &result) == AKS_POOL_OK);
            require(result.completed == 3 && pool->graph_started == 1);
            for (unsigned i = 0; i < 3; ++i) ++expected[i];
            require(aks_pool_run_graph(pool, fork, &result) == AKS_POOL_OK);
            require(result.completed == 66 && pool->graph_started == 8);
            for (auto &count : expected) ++count;
            require(aks_pool_run_graph(pool, empty, &result) == AKS_POOL_OK);
            require(result.completed == 3 && pool->graph_started >= 2 && pool->graph_started <= 3);
            for (unsigned i = 0; i < 3; ++i) ++expected[i];
            require(aks_pool_run(pool, tasks, 66, AKS_POOL_STATIC, &result) == AKS_POOL_OK);
            require(result.completed == 66);
            for (auto &count : expected) ++count;
        }
        for (unsigned i = 0; i < 66; ++i) require(values[i].calls.load() == expected[i]);
        require(aks_graph_destroy(chain) == AKS_POOL_OK);
        require(aks_graph_destroy(fork) == AKS_POOL_OK);
        require(aks_graph_destroy(empty) == AKS_POOL_OK);
        require(aks_pool_destroy(pool) == AKS_POOL_OK);
        std::puts("DEMAND_GRAPH_PASS 300 graphs, 100 stages, exactly-once counts");
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
