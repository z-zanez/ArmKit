#include AKS_MODE_SOURCE
#include <cstdio>

static void check(bool value) {
    if (!value) throw std::runtime_error("execution mode contract");
}

static int increment(void **, void **outputs, const int64_t *, void *) {
    ++*static_cast<int *>(outputs[0]);
    return 0;
}

int main() {
    try {
        const int bits = 8192;
        cpu_set_t *allowed = CPU_ALLOC(bits);
        check(allowed != nullptr);
        const auto bytes = CPU_ALLOC_SIZE(bits);
        CPU_ZERO_S(bytes, allowed);
        check(sched_getaffinity(0, bytes, allowed) == 0);
        std::vector<int32_t> cpus;
        for (int i = 0; i < bits && cpus.size() < 4; ++i)
            if (CPU_ISSET_S(i, bytes, allowed)) cpus.push_back(i);
        CPU_FREE(allowed);
        check(cpus.size() == 4);
        aks_pool_config config{AKS_POOL_ABI, 4, cpus.data(), 0, 0};
        aks_pool *pool = nullptr;
        check(aks_pool_create(&config, &pool) == 0);
        int values[4]{};
        void *outputs[4][1];
        aks_task tasks[4];
        aks_graph_node nodes[4];
        for (int i = 0; i < 4; ++i) {
            outputs[i][0] = &values[i];
            tasks[i] = {increment, nullptr, outputs[i], nullptr, nullptr};
            nodes[i] = {&tasks[i], 1, nullptr, 0};
        }
        aks_graph *graph = nullptr;
        check(aks_graph_create(nodes, 4, &graph) == 0);
        aks_pool_result result;
        check(aks_pool_run(pool, tasks, 4, AKS_POOL_CALLER, &result) == 0);
        check(pool->inbox->transitions == 0);
        for (int repeat = 0; repeat < 100; ++repeat) {
            check(aks_pool_run_graph(pool, graph, &result) == 0 && result.completed == 4);
        }
        check(pool->inbox->transitions == 0);
        uint64_t transitions = 0;
        for (int repeat = 0; repeat < 100; ++repeat) {
            aks_pool *view = nullptr;
            const uint32_t budget = 1 + repeat % 4;
            check(aks_pool_view_create(pool, budget, &view) == 0);
            for (int inner = 0; inner < 3; ++inner) {
                check(aks_pool_run(view, tasks, 4, inner % 2, &result) == 0 && result.completed == 4);
                check(pool->inbox->transitions == transitions + 1);
            }
            ++transitions;
            check(aks_pool_run(view, tasks, 4, AKS_POOL_CALLER, &result) == 0);
            check(pool->inbox->transitions == transitions);
            for (int inner = 0; inner < 3; ++inner) {
                check(aks_pool_run_graph(view, graph, &result) == 0 && result.completed == 4);
                check(pool->inbox->transitions == transitions + 1);
            }
            ++transitions;
            check(pool->threads.size() == 4 && pool->inbox->switching == 0);
            check(aks_pool_destroy(view) == 0);
        }
        for (int value : values) check(value == 801);
        check(aks_graph_destroy(graph) == 0);
        check(aks_pool_destroy(pool) == 0);
        // Shutdown must also wake workers parked in the stage receiver.
        check(aks_pool_create(&config, &pool) == 0);
        check(aks_pool_run(pool, tasks, 1, AKS_POOL_STATIC, &result) == 0);
        check(aks_pool_destroy(pool) == 0);
        std::puts("EXECUTION_MODE_PASS 200 transitions 801 visits per task 4 workers");
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
