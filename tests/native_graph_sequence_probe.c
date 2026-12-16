#define _GNU_SOURCE
#include "graph_sequence.h"
#include "grid_slots.h"
#include <sched.h>
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "check failed at %d\n", __LINE__); return 1; } } while (0)

static int prepare(void **in, void **out, const int64_t *strides, void *workspace) {
    (void)strides; (void)workspace;
    int i = *(int *)in[0];
    *(int *)out[0] = ((int *)in[1])[i] * 3;
    return 0;
}

static int consume(void **in, void **out, const int64_t *strides, void *workspace) {
    (void)strides;
    int value = *(int *)in[0];
    for (int i = 0; i < 7; ++i) value += ((int *)in[1])[i];
    *(int *)workspace = value;
    *(int *)out[0] = value;
    return 0;
}

int main(void) {
    cpu_set_t available;
    CHECK(!sched_getaffinity(0, sizeof(available), &available));
    int32_t cpus[4], workers = 0;
    for (int i = 0; i < CPU_SETSIZE && workers < 4; ++i)
        if (CPU_ISSET(i, &available)) cpus[workers++] = i;
    CHECK(workers > 0);
    aks_pool *pool = NULL;
    aks_pool_config config = {1, (uint32_t)workers, cpus, 0, 0};
    CHECK(!aks_pool_create(&config, &pool));
    int input[7], packed[7], output[37], scratch[4];
    void *inputs[] = {NULL, input}, *packed_in[] = {NULL, packed};
    void *packed_out[] = {packed}, *outputs[] = {output};
    aks_grid_pointer ip[] = {{0, 0}, {0, -1}}, op[] = {{sizeof(int), -1}};
    aks_grid_stage a = {{prepare, inputs, packed_out, NULL, NULL}, ip, 2, op, 1, 0, NULL, 0};
    aks_grid_stage b = {{consume, packed_in, outputs, NULL, scratch}, ip, 2, op, 1, sizeof(int), NULL, 0};
    uint64_t ashape = 7, bshape = 37;
    aks_graph *graphs[2];
    CHECK(!aks_grid_create(&a, 1, &ashape, 1, &graphs[0]));
    CHECK(!aks_grid_create_slots(&b, 1, &bshape, 1, workers, &graphs[1]));
    aks_graph_sequence *sequence = NULL;
    CHECK(!aks_graph_sequence_create(graphs, 2, &sequence));
    aks_pool_result result;
    for (int seed = 0; seed < 3; ++seed) {
        int sum = 0;
        for (int i = 0; i < 7; ++i) { input[i] = seed + i; sum += input[i] * 3; }
        CHECK(!aks_pool_run_graph_sequence(pool, sequence, &result));
        CHECK(result.completed == 44);
        for (int i = 0; i < 37; ++i) CHECK(output[i] == sum + i);
    }
    pid_t child = fork();
    CHECK(child >= 0);
    if (!child) {
        aks_graph_sequence *copy = NULL;
        int ok = aks_pool_run_graph_sequence(pool, sequence, &result) == AKS_POOL_FORKED
            && aks_graph_sequence_destroy(sequence) == AKS_POOL_FORKED
            && aks_graph_sequence_create(graphs, 2, &copy) == AKS_POOL_FORKED;
        _exit(ok ? 0 : 1);
    }
    int status;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(!aks_graph_sequence_destroy(sequence));
    CHECK(!aks_graph_destroy(graphs[0]));
    CHECK(!aks_graph_destroy(graphs[1]));
    CHECK(!aks_pool_destroy(pool));
    puts("GRAPH_SEQUENCE_C_PASS");
    return 0;
}
