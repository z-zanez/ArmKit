#include AKS_POOL_SOURCE
#include <cstdio>
#include <stdexcept>

static void require(bool value) {
    if (!value) throw std::runtime_error("grid participation invariant");
}

struct stage_state {
    unsigned index;
    std::vector<uint64_t> parents;
    std::atomic<unsigned> (*done)[8];
};

static int task(void **inputs, void **, const int64_t *, void *workspace) {
    auto &state = *static_cast<stage_state *>(workspace);
    const auto program = *static_cast<int32_t *>(inputs[0]);
    for (auto parent : state.parents)
        if (state.done[program][parent].load(std::memory_order_acquire) != 1) return 19;
    return state.done[program][state.index].fetch_add(1, std::memory_order_release) ? 20 : 0;
}

static void bounds() {
    uint32_t seed = 973;
    for (unsigned trial = 0; trial < 128; ++trial) {
        std::vector<uint64_t> parents[8];
        aks_grid_stage stages[8]{};
        for (unsigned i = 0; i < 8; ++i) {
            for (unsigned j = 0; j < i; ++j) {
                seed = 1664525U * seed + 1013904223U;
                if ((seed >> 16) % 3 == 0) {
                    parents[i].push_back(j);
                }
            }
            stages[i].task.function = task;
            stages[i].dependencies = parents[i].data();
            stages[i].dependency_count = parents[i].size();
        }
        uint64_t shape = 1;
        aks_graph *graph = nullptr;
        require(aks_grid_create(stages, 8, &shape, 1, &graph) == 0);
        require(graph->grid->range_workers(32) == 1);
        require(aks_graph_destroy(graph) == 0);
    }
}

int main() {
    try {
        bounds();
        const int bits = static_cast<int>(sysconf(_SC_NPROCESSORS_CONF));
        cpu_set_t *mask = CPU_ALLOC(bits);
        require(mask != nullptr);
        CPU_ZERO_S(CPU_ALLOC_SIZE(bits), mask);
        require(!sched_getaffinity(0, CPU_ALLOC_SIZE(bits), mask));
        std::vector<int32_t> cpus;
        for (int cpu = 0; cpu < bits && cpus.size() < 8; ++cpu)
            if (CPU_ISSET_S(cpu, CPU_ALLOC_SIZE(bits), mask)) cpus.push_back(cpu);
        CPU_FREE(mask);
        require(cpus.size() == 8);
        aks_pool_config config{AKS_POOL_ABI, 8, cpus.data(), 0, 0};
        aks_pool *pool = nullptr;
        require(aks_pool_create(&config, &pool) == 0);
        unsigned runs = 0;
        for (unsigned budget : {1U, 2U, 4U, 8U}) {
            aks_pool *view = nullptr;
            require(aks_pool_view_create(pool, budget, &view) == 0);
            for (uint64_t programs : {1U, 2U, 4U, 7U, 8U, 9U})
                for (uint64_t slots : {0U, 1U, 2U})
                    for (unsigned kind = 0; kind < 3; ++kind) {
                        const unsigned count = kind == 0 ? 1 : kind == 1 ? 3 : 4;
                        std::atomic<unsigned> done[9][8]{};
                        stage_state state[4];
                        aks_grid_stage stages[4]{};
                        void *inputs[4][1]{};
                        aks_grid_pointer coordinate{0, 0};
                        for (unsigned i = 0; i < count; ++i) {
                            state[i] = {i, {}, done};
                            if (i) state[i].parents = kind == 1 ? std::vector<uint64_t>{i - 1}
                                : i == 3 ? std::vector<uint64_t>{1, 2} : std::vector<uint64_t>{0};
                            stages[i] = {{task, inputs[i], nullptr, nullptr, &state[i]},
                                &coordinate, 1, nullptr, 0, 0, state[i].parents.data(), state[i].parents.size()};
                        }
                        aks_graph *graph = nullptr;
                        require(create_grid(stages, count, &programs, 1, slots, &graph) == 0);
                        aks_graph_sequence *sequence = nullptr;
                        require(aks_graph_sequence_create(&graph, 1, &sequence) == 0);
                        const auto frames = std::min(programs, slots ? slots : programs);
                        for (unsigned repeat = 0; repeat < 4; ++repeat) {
                            const unsigned expected = std::min<uint64_t>(budget, frames);
                            for (auto &row : done) for (auto &value : row) value.store(0);
                            aks_pool_result result{};
                            const int status = repeat % 2 ? aks_pool_run_graph_sequence(view, sequence, &result)
                                                          : aks_pool_run_graph(view, graph, &result);
                            require(status == 0 && result.completed == programs * count);
                            require(graph->grid->range_workers(budget) == expected);
                            require(graph->grid->host_slots() == expected);
                            for (unsigned p = 0; p < programs; ++p)
                                for (unsigned i = 0; i < count; ++i) require(done[p][i].load() == 1);
                            ++runs;
                        }
                        require(aks_graph_sequence_destroy(sequence) == 0);
                        require(aks_graph_destroy(graph) == 0);
                    }
            require(aks_pool_destroy(view) == 0);
        }
        require(aks_pool_destroy(pool) == 0);
        std::printf("GRID_PARTICIPATION_PASS bounds=128 runs=%u\n", runs);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
