#include "loop.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <sched.h>
#include <stdexcept>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

static void check(bool value) { if (!value) throw std::runtime_error("loop pool assertion failed"); }
struct state { std::atomic<bool> entered{false}, release{true}; int fail_at=-1; };
static int task(void **inputs, void **outputs, const int64_t *, void *) {
    auto &s=*static_cast<state *>(inputs[0]);
    s.entered=true;
    while (!s.release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    auto &value=*static_cast<int *>(outputs[0]);
    if (value == s.fail_at) return 19;
    ++value;
    return 0;
}

int main() {
    try {
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        check(sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
        int32_t cpu=-1;
        for (int i=0; i<CPU_SETSIZE; ++i) if (CPU_ISSET(i, &allowed)) { cpu=i; break; }
        check(cpu >= 0);
        aks_pool_config config{AKS_POOL_ABI, 1, &cpu, 0, 0};
        aks_pool *pool=nullptr;
        check(aks_pool_create(&config, &pool) == 0);
        for (uint32_t policy : {AKS_POOL_STATIC, AKS_POOL_DYNAMIC, AKS_POOL_CALLER}) {
            state s;
            int values[8]={0,1,2,3,4,5,6,7};
            void *inputs[]={&s}, *outputs[]={values};
            int64_t deltas[]={0, sizeof(int)};
            aks_loop_task item{{task, inputs, outputs, nullptr, nullptr}, 1, 1, 0, deltas};
            aks_loop_node nodes[]={
                {AKS_LOOP_BEGIN, 0, 8, 0, 1, nullptr, 0, 0},
                {AKS_LOOP_STAGE, 0, 0, 0, 0, &item, 1, policy},
                {AKS_LOOP_END, 0, 0, 0, 0, nullptr, 0, 0}};
            aks_loop *loop=nullptr;
            check(aks_loop_create(nodes, 3, 1, &loop) == 0);
            aks_pool_result result;
            s.fail_at=3;
            check(aks_pool_run_loop(pool, loop, &result) == AKS_POOL_TASK_FAILED);
            check(result.completed == 3 && result.failed_task == 3 && result.task_status == 19);
            for (int i=0; i<8; ++i) check(values[i] == i+(i<3));
            s.fail_at=-1;
            check(aks_pool_run_loop(pool, loop, &result) == 0 && result.completed == 8);
            for (int i=0; i<8; ++i) check(values[i] == i+(i<3)+1);
            s.entered=false; s.release=false;
            int status=-1;
            std::thread submit([&] { status=aks_pool_run_loop(pool, loop, &result); });
            auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
            while (!s.entered.load() && std::chrono::steady_clock::now()<deadline) std::this_thread::yield();
            bool entered=s.entered.load();
            int cancelled=aks_pool_cancel(pool);
            s.release=true;
            submit.join();
            check(entered && cancelled == 1 && status == AKS_POOL_CANCELLED && result.completed == 1);
            check(aks_pool_cancel(pool) == 0);
            check(aks_pool_run_loop(pool, loop, &result) == 0 && result.completed == 8);
            cpu_set_t restored;
            check(sched_getaffinity(0, sizeof(restored), &restored) == 0 && CPU_EQUAL(&allowed, &restored));
            pid_t child=fork(); check(child>=0);
            if (!child) _exit(aks_pool_run_loop(pool, loop, &result) == AKS_POOL_FORKED ? 0 : 1);
            int child_status;
            check(waitpid(child, &child_status, 0) == child && WIFEXITED(child_status) && !WEXITSTATUS(child_status));
            aks_task region{};
            if (policy != AKS_POOL_CALLER) {
                check(aks_loop_region_task(loop, &region) == AKS_POOL_INVALID);
            } else {
                check(aks_loop_region_task(loop, &region) == 0);
                for (uint32_t outer : {AKS_POOL_STATIC, AKS_POOL_DYNAMIC, AKS_POOL_CALLER}) {
                    s.fail_at=values[3];
                    check(aks_pool_run(pool, &region, 1, outer, &result) == AKS_POOL_TASK_FAILED);
                    check(result.failed_task == 0 && result.task_status == 19);
                    s.fail_at=-1;
                    check(aks_pool_run(pool, &region, 1, outer, &result) == 0 && result.completed == 1);
                    s.entered=false; s.release=false;
                    std::thread region_submit([&] { status=aks_pool_run(pool, &region, 1, outer, &result); });
                    deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
                    while (!s.entered.load() && std::chrono::steady_clock::now()<deadline) std::this_thread::yield();
                    entered=s.entered.load();
                    cancelled=aks_pool_cancel(pool);
                    s.release=true;
                    region_submit.join();
                    check(entered && cancelled == 1 && status == AKS_POOL_CANCELLED);
                    check(aks_pool_run(pool, &region, 1, outer, &result) == 0 && result.completed == 1);
                }
            }
            check(aks_loop_destroy(loop) == 0);
        }
        check(aks_pool_destroy(pool) == 0);
        std::puts("LOOP_POOL_PASS policies=3 failure=3 cancel=3 replay=6 fork=3");
        return 0;
    } catch (const std::exception &e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
