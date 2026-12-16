#include "grid_slots.h"
#include "graph_sequence.h"
#include "loop_program.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <functional>
#include <limits>
#include <climits>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <sys/prctl.h>
#ifdef __aarch64__
#include <sys/auxv.h>
#endif
#include <sys/syscall.h>
#include <omp.h>
#include <time.h>
#include <unistd.h>
#include <vector>

static thread_local aks_pool *worker_pool = nullptr;
static constexpr uint64_t no_task = std::numeric_limits<uint64_t>::max();

struct aks_loop {
    pid_t pid = getpid();
    std::mutex gate;
    aks_detail::loop_program program;
    aks_loop(const aks_loop_node *nodes, uint64_t count, uint32_t axes) : program(nodes, count, axes) {}
};


#include "grid_program.h"
using aks_detail::grid_program;

struct aks_graph {
    pid_t pid = getpid();
    std::mutex gate;
    std::vector<aks_task> tasks;
    std::vector<uint64_t> offsets, order;
    std::vector<std::vector<uint64_t>> parents;
    std::vector<unsigned char> tokens;
    std::unique_ptr<grid_program> grid;
    uint32_t host_workers=0;
    uint64_t total() const { return grid ? grid->total() : tasks.size(); }
};


using range_visit = int (*)(void *, const aks_task *, uint64_t, uint64_t);
using range_walk = int (*)(const aks_task *, void *, range_visit, uint64_t);
struct compiled_walk {
    bool direct = false;
    void *scoped_stage = nullptr;
    void *stream_cancel = nullptr;
    bool streaming_vectors_only = false;
    range_walk function = nullptr;
    std::vector<aks_task> stages;
    aks_pool_result result{};
    aks_pool *pool = nullptr;
    int status = 0;
    uint64_t row_group = 1;
};

// Each lane writes completion counts throughout a call. Keep neighbouring
// lanes off the same cache line and publish the observed OS thread separately.
struct alignas(128) lane_result {
    aks_pool_result result{};
    std::atomic<int64_t> tid{0};
};

struct aks_pool {
    pid_t pid=getpid();
    aks_pool *parent=nullptr;
    std::atomic<uint32_t> references{1};
    std::atomic<bool> closed{false};
    std::vector<aks_worker_info> info;
    std::vector<lane_result> slots;
    int mask_bits;
    uint32_t sve_bytes, sme_bytes;
    int init_error=0;
    std::mutex gate, mutex;
    uint64_t lease=0, active_lease=0, next_lease=0;
    bool active=false;
    std::atomic<bool> stop{false}, cancelled{false};
    std::vector<aks_pool_trace_record> trace_records;
    std::atomic<uint64_t> trace_next{0};
    uint64_t trace_submission = 0, trace_base = 0, trace_start = 0;
    pid_t trace_owner = 0;

    static uint64_t now() noexcept {
        timespec stamp{};
        if (clock_gettime(CLOCK_MONOTONIC, &stamp)) return 0;
        return static_cast<uint64_t>(stamp.tv_sec) * 1000000000ULL + stamp.tv_nsec;
    }

    int invoke(const aks_task &task, uint64_t index) noexcept {
        aks_pool_trace_record *record = nullptr;
        if (!trace_records.empty()) {
            const auto slot = trace_next.fetch_add(1, std::memory_order_relaxed);
            if (slot < trace_records.size()) {
                record = &trace_records[slot];
                record->submission = trace_submission;
                record->task = index;
                record->tid = syscall(SYS_gettid);
                record->cpu = sched_getcpu();
                record->started_ns = now();
            }
        }
        int status;
        try { status = task.function(task.inputs, task.outputs, task.strides, task.workspace); }
        catch (...) { status = std::numeric_limits<int32_t>::min(); }
        if (record) {
            record->finished_ns = now();
            record->status = status;
        }
        return status;
    }

#if defined(__aarch64__) && defined(__clang__) && __clang_major__ >= 17
    static int stream_cancelled(void *owner) __arm_streaming_compatible {
        return static_cast<aks_pool *>(owner)->stop.load(std::memory_order_relaxed);
    }
    __attribute__((target("sme")))
    static int preserved_cancel(void *owner) __arm_streaming_compatible __arm_preserves("za") {
        return static_cast<aks_pool *>(owner)->stop.load(std::memory_order_relaxed);
    }
#endif
    static void execute_walk(compiled_walk &walk) noexcept {
        if (walk.direct && walk.pool->trace_records.empty()) {
            // Keep the corresponding C layout in grid_serial_walk.source.
            struct direct_context {
                void *pool;
                int (*cancelled)(void *);
                uint64_t *completed, *failed_task;
                int32_t *task_status;
                uint64_t current;
                void *stream_cancel, *scoped_stage;
            };
            auto cancelled = [](void *pool) -> int {
                return static_cast<aks_pool *>(pool)->stop.load(std::memory_order_relaxed);
            };
            direct_context ctx{walk.pool, cancelled, &walk.result.completed, &walk.result.failed_task,
                               &walk.result.task_status, no_task, walk.stream_cancel, walk.scoped_stage};
            try { walk.status = walk.function(walk.stages.data(), &ctx, nullptr, walk.row_group); }
            catch (...) {
                walk.result.failed_task = ctx.current;
                walk.result.task_status = std::numeric_limits<int32_t>::min();
                walk.status = 1;
            }
            return;
        }
        auto visit = [](void *opaque, const aks_task *task, uint64_t local, uint64_t logical) -> int {
            auto &walk = *static_cast<compiled_walk *>(opaque);
            if (walk.pool->stop.load(std::memory_order_relaxed)) return 1;
            const int status = walk.pool->invoke(*task, local);
            if (status) {
                walk.result.failed_task = logical;
                walk.result.task_status = status;
                return 1;
            }
            ++walk.result.completed;
            return 0;
        };
        try { walk.status = walk.function(walk.stages.data(), &walk, visit, walk.row_group); }
        catch (...) { walk.status = -1; }
    }
    aks_pool(const aks_pool_config &c,int bits): info(c.workers),slots(c.workers),mask_bits(bits),
        sve_bytes(c.sve_bytes),sme_bytes(c.sme_bytes) {
        for(unsigned i=0;i<c.workers;++i) info[i]={0,c.cpus[i],sve_bytes,sme_bytes};
    }
    aks_pool(aks_pool *owner,uint32_t workers): parent(owner),
        info(owner->info.begin(),owner->info.begin()+workers),mask_bits(owner->mask_bits),
        sve_bytes(owner->sve_bytes),sme_bytes(owner->sme_bytes) { ++parent->references; }
    ~aks_pool() { if(parent && --parent->references==0) delete parent; }
};

static aks_pool *pool_root(aks_pool *pool) { return pool->parent ? pool->parent : pool; }

static bool valid_length(uint32_t bytes) { return !bytes || (bytes >= 16 && bytes <= 256 && bytes % 16 == 0); }

#ifdef __aarch64__
// The ABI enters in non-streaming mode. Read the current thread's VL/SVL
// directly, including after host code changes them between invocations.
static bool set_length_if_needed(uint32_t requested, int get, int set, int &saved) {
    const int original=prctl(get,0UL,0UL,0UL,0UL);
    if(original<0) return false;
    const unsigned long flags=static_cast<unsigned>(original)&~65535U;
    const int actual=prctl(set,flags|requested,0UL,0UL,0UL);
    if(actual<0) return false;
    saved=original;
    return (static_cast<unsigned>(actual)&65535U)==requested;
}
static bool enter_vector_lengths(uint32_t sve, uint32_t sme, int &old_sve, int &old_sme) {
    static const bool has_sve = (getauxval(AT_HWCAP) & (1UL << 22)) != 0;
    static const bool has_sme = (getauxval(AT_HWCAP2) & (1UL << 23)) != 0;
    if (sve) {
        if (!has_sve) return false;
        register unsigned long bytes asm("x0");
        asm volatile(".inst 0x04bf5020" : "=r"(bytes)); // rdvl x0, #1
        if (bytes != sve && !set_length_if_needed(sve,51,50,old_sve)) return false;
    }
    if (sme) {
        if (!has_sme) return false;
        register unsigned long bytes asm("x0");
        asm volatile(".inst 0x04bf5820" : "=r"(bytes)); // rdsvl x0, #1
        if (bytes != sme && !set_length_if_needed(sme,64,63,old_sme)) return false;
    }
    return true;
}
#endif


struct active_submission {
    aks_pool *root;
    active_submission(aks_pool *p,uint32_t,uint64_t lease):root(p) {
        std::lock_guard<std::mutex> lock(p->mutex);
        p->stop=false; p->cancelled=false; p->active=true; p->active_lease=lease;
        if(!p->trace_records.empty()) ++p->trace_submission;
    }
    ~active_submission() {
        std::lock_guard<std::mutex> lock(root->mutex);
        root->active=false;
    }
};

struct work_range { uint64_t first, last; };
static work_range split(uint64_t count,unsigned lane,unsigned width) {
    uint64_t chunk=count/width, extra=count%width;
    uint64_t first=lane*chunk+std::min<uint64_t>(lane,extra);
    return {first,first+chunk+(lane<extra)};
}

static void invoke_one(aks_pool *root,const aks_task &task,uint64_t logical,aks_pool_result &slot) {
    if(root->stop.load(std::memory_order_relaxed) || slot.task_status) return;
    int status=root->invoke(task,logical);
    if(status) {
        slot.failed_task=logical; slot.task_status=status;
        root->stop.store(true,std::memory_order_relaxed);
    } else ++slot.completed;
}

template<class Body> static int team(aks_pool *p,unsigned width,aks_pool_result *result,Body body,
                                     unsigned caller_budget=0) {
    cpu_set_t caller;
    if(sched_getaffinity(0,sizeof(caller),&caller)) return AKS_POOL_CALLER_STATE;
    cpu_set_t caller_domain;
    if (caller_budget) {
        CPU_ZERO(&caller_domain);
        for (unsigned i=0;i<caller_budget;++i) {
            const int cpu=p->info[i].cpu;
            if (cpu<CPU_SETSIZE && CPU_ISSET(cpu,&caller)) CPU_SET(cpu,&caller_domain);
        }
        if (!CPU_COUNT(&caller_domain)) return AKS_POOL_CALLER_STATE;
    }
    if(omp_get_level()) {
        if(sched_setaffinity(0,sizeof(caller),&caller)) return AKS_POOL_CALLER_STATE;
        return AKS_POOL_REENTRANT;
    }
    std::atomic<int> error{0};
    std::atomic<bool> restore_failed{false};
#pragma omp parallel num_threads(width) if(width>1)
    {
        const unsigned lane=omp_get_thread_num();
        const int cpu=p->info[lane].cpu;
        cpu_set_t previous,only;
        bool changed=false;
        if(static_cast<unsigned>(omp_get_num_threads())!=width || cpu>=CPU_SETSIZE ||
           sched_getaffinity(0,sizeof(previous),&previous)) error=AKS_POOL_WORKER_INIT;
        else {
            if (caller_budget) only=caller_domain;
            else { CPU_ZERO(&only); CPU_SET(cpu,&only); }
            if (!CPU_EQUAL(&previous,&only)) {
                if(sched_setaffinity(0,sizeof(only),&only)) error=caller_budget?AKS_POOL_CALLER_STATE:AKS_POOL_WORKER_INIT;
                else changed=true;
            }
        }
#if defined(__aarch64__)
        int old_sve=-1, old_sme=-1;
        if (!enter_vector_lengths(p->sve_bytes,p->sme_bytes,old_sve,old_sme)) error=AKS_POOL_WORKER_INIT;
#endif
        auto &slot=p->slots[lane].result;
        slot={0,no_task,0};
        p->slots[lane].tid.store(syscall(SYS_gettid),std::memory_order_relaxed);
        if (lane==0 && static_cast<unsigned>(omp_get_num_threads())<width)
            for (unsigned i=omp_get_num_threads(); i<width; ++i)
                p->slots[i].result={0,no_task,0};
#pragma omp barrier
        if(!error.load()) {
            worker_pool=p;
            body(lane,width,slot);
            worker_pool=nullptr;
        }
#if defined(__aarch64__)
        if(old_sme>=0 && prctl(63,static_cast<unsigned long>(old_sme),0UL,0UL,0UL)!=old_sme) restore_failed=true;
        if(old_sve>=0 && prctl(50,static_cast<unsigned long>(old_sve),0UL,0UL,0UL)!=old_sve) restore_failed=true;
#endif
        if(changed && sched_setaffinity(0,sizeof(previous),&previous)) restore_failed=true;
    }
    cpu_set_t current;
    if(sched_getaffinity(0,sizeof(current),&current) ||
       (!CPU_EQUAL(&caller,&current) && sched_setaffinity(0,sizeof(caller),&caller)))
        error=AKS_POOL_CALLER_STATE;
    *result={0,no_task,0};
    for(unsigned i=0;i<width;++i) {
        const auto& slot=p->slots[i].result;
        result->completed+=slot.completed;
        if(slot.failed_task<result->failed_task) {
            result->failed_task=slot.failed_task; result->task_status=slot.task_status;
        }
    }
    if(restore_failed) return AKS_POOL_CALLER_STATE;
    if(error.load()) return error.load();
    if(result->task_status) return AKS_POOL_TASK_FAILED;
    return p->cancelled ? AKS_POOL_CANCELLED : AKS_POOL_OK;
}

static void run_stage(aks_pool *p,const aks_stage &s,uint64_t offset,unsigned lane,unsigned width,
                      aks_pool_result &slot) {
    work_range r=split(s.count,lane,width);
    if(s.policy==AKS_POOL_CALLER || s.policy==AKS_POOL_AUTO_SERIAL) r={0,lane?0:s.count};
    else if(s.policy==AKS_POOL_STATIC_COMPANION && width>1)
        r=lane ? split(s.count-1,lane-1,width-1) : work_range{s.count-1,s.count};
    for(uint64_t i=r.first;i<r.last && !p->stop.load(std::memory_order_relaxed);++i)
        invoke_one(p,s.tasks[i],offset+i,slot);
}

// OpenMP owns the ordering of independent branches. Emit siblings in topological
// order so a parent's completion token already exists when its child is issued.
static void submit_branches(aks_pool *p, aks_graph *g, uint64_t offset, unsigned width) {
    auto *done = g->tokens.data();
    auto *gate = done + g->order.size();
    for (auto node : g->order) {
        for (auto parent : g->parents[node]) {
#pragma omp task depend(in:done[parent]) depend(inout:gate[node])
            {}
        }
#pragma omp task depend(in:gate[node]) depend(out:done[node])
        {
            const auto first = g->offsets[node], end = g->offsets[node + 1];
            const auto chunks = std::min<uint64_t>(width, end - first);
            if (chunks == 1) {
                auto &slot = p->slots[omp_get_thread_num()].result;
                for (auto i = first; i < end; ++i) invoke_one(p, g->tasks[i], offset + i, slot);
            } else {
#pragma omp taskgroup
                {
                    for (unsigned chunk = 0; chunk < chunks; ++chunk) {
                        const auto r = split(end - first, chunk, chunks);
#pragma omp task firstprivate(r)
                        {
                            auto &slot = p->slots[omp_get_thread_num()].result;
                            for (auto j = r.first; j < r.last; ++j)
                                invoke_one(p, g->tasks[first + j], offset + first + j, slot);
                        }
                    }
                }
            }
        }
    }
}

static void run_graph_lane(aks_pool *p,aks_graph *g,uint64_t offset,unsigned lane,
                           unsigned width,aks_pool_result &slot) {
    if(g->grid) {
        auto &grid=*g->grid;
        unsigned active=grid.range_workers(width);
        if(lane>=active) return;
        work_range r=split(grid.program_count(),lane,active);
        if (grid.has_partition() && p->trace_records.empty()) {
            auto stopped=[](void *context) -> int {
                return static_cast<aks_pool *>(context)->stop.load(std::memory_order_relaxed);
            };
            uint64_t completed=0;
            int status=0;
            try { status=grid.run_partition(lane,active,stopped,p,completed); }
            catch (...) { status=std::numeric_limits<int32_t>::min(); }
            slot.completed+=completed;
            if (status) {
                slot.failed_task=offset+r.first+completed;
                slot.task_status=status;
                p->stop.store(true,std::memory_order_relaxed);
            }
            return;
        }
        for(uint64_t i=r.first;i<r.last && !p->stop.load(std::memory_order_relaxed);++i) {
            grid.bind_owned(lane,i);
            uint64_t base=offset+grid.bound_program(lane)*grid.stage_count();
            for(size_t k=0;k<grid.stage_count();++k) invoke_one(p,grid.owned_task(lane,k),base+k,slot);
        }
        return;
    }
    if (!g->tokens.empty() && width > 1) {
#pragma omp single
        {
#pragma omp taskgroup
            { submit_branches(p, g, offset, width); }
        }
        return;
    }
    for(auto node:g->order) {
        const auto first=g->offsets[node];
        auto r=split(g->offsets[node+1]-first,lane,width);
        for(uint64_t i=r.first;i<r.last;++i) invoke_one(p,g->tasks[first+i],offset+first+i,slot);
        // The enclosing submission joins the last node before its next consumer.
        if (node != g->order.back()) {
#pragma omp barrier
        }
    }
}

extern "C" int aks_pool_create(const aks_pool_config *config, aks_pool **output) {
    if (!output) return AKS_POOL_INVALID;
    *output = nullptr;
    if (worker_pool) return AKS_POOL_REENTRANT;
    if (!config || config->abi != AKS_POOL_ABI || !config->workers || !config->cpus ||
        !valid_length(config->sve_bytes) || !valid_length(config->sme_bytes)) return AKS_POOL_INVALID;
    long configured = sysconf(_SC_NPROCESSORS_CONF);
    if (configured < 1 || config->workers > static_cast<uint64_t>(configured)) return AKS_POOL_INVALID;
    const int bits = static_cast<int>(configured);
    cpu_set_t *allowed = CPU_ALLOC(bits);
    if (!allowed) return AKS_POOL_INTERNAL;
    const size_t bytes = CPU_ALLOC_SIZE(bits);
    CPU_ZERO_S(bytes, allowed);
    if (sched_getaffinity(0, bytes, allowed)) { CPU_FREE(allowed); return AKS_POOL_WORKER_INIT; }
    bool valid = true;
    for (uint32_t i = 0; i < config->workers; ++i) {
        const int cpu = config->cpus[i];
        if (cpu < 0 || cpu >= bits || !CPU_ISSET_S(cpu, bytes, allowed)) valid = false;
        for (uint32_t j = 0; j < i; ++j) if (config->cpus[j] == cpu) valid = false;
    }
    CPU_FREE(allowed);
    if (!valid) return AKS_POOL_INVALID;
    try {
        auto pool = new aks_pool(*config, bits);
        if (pool->init_error) { delete pool; return AKS_POOL_WORKER_INIT; }
        *output = pool;
        return AKS_POOL_OK;
    } catch (...) { return AKS_POOL_INTERNAL; }
}

extern "C" int aks_pool_run(aks_pool *pool, const aks_task *tasks, uint64_t count,
                             uint32_t policy, aks_pool_result *result) {
    const aks_stage stage = {tasks, count, policy};
    return aks_pool_run_stages(pool, &stage, 1, result);
}

static int create_view(aks_pool *pool, uint32_t workers, aks_pool **output, bool independent) {
    if (!output) return AKS_POOL_INVALID;
    *output = nullptr;
    if (!pool || !workers || workers > pool->info.size()) return AKS_POOL_INVALID;
    if (pool->pid != getpid()) return AKS_POOL_FORKED;
    if (worker_pool) return AKS_POOL_REENTRANT;
    const uint64_t lease = pool->lease;
    pool = pool_root(pool);
    try {
        std::lock_guard<std::mutex> submission(pool->gate);
        if (pool->closed) return AKS_POOL_INVALID;
        if (independent && pool->next_lease == UINT64_MAX) return AKS_POOL_INVALID;
        *output = new aks_pool(pool, workers);
        (*output)->lease = independent ? ++pool->next_lease : lease;
        return AKS_POOL_OK;
    } catch (...) { return AKS_POOL_INTERNAL; }
}

extern "C" int aks_pool_view_create(aks_pool *pool, uint32_t workers, aks_pool **output) {
    return create_view(pool, workers, output, false);
}

extern "C" int aks_pool_lease_create(aks_pool *pool, uint32_t workers, aks_pool **output) {
    return create_view(pool, workers, output, true);
}


extern "C" int aks_pool_run_stages(aks_pool *pool, const aks_stage *stages,
                                    uint64_t count, aks_pool_result *result) {
    if (!pool || !result || (!stages && count) ||
        count > std::numeric_limits<size_t>::max() / sizeof(aks_stage)) return AKS_POOL_INVALID;
    *result = {0, no_task, 0};
    if (pool->pid != getpid()) return AKS_POOL_FORKED;
    if (worker_pool) return AKS_POOL_REENTRANT;
    const uint32_t workers = static_cast<uint32_t>(pool->info.size());
    const uint64_t lease = pool->lease;
    pool = pool_root(pool);
    uint64_t total = 0;
    bool caller_only = true;
    for (uint64_t s = 0; s < count; ++s) {
        const auto &stage = stages[s];
        if (stage.count && stage.policy != AKS_POOL_CALLER) caller_only=false;
        if ((!stage.tasks && stage.count) || stage.policy > AKS_POOL_AUTO_SERIAL ||
            (stage.policy == AKS_POOL_AUTO_SERIAL && workers != 1) ||
            (stage.policy == AKS_POOL_STATIC_PARTICIPANT && (workers < 2 || stage.count < workers || stage.count % workers)) ||
            (stage.policy == AKS_POOL_STATIC_COMPANION && stage.count < 2) ||
            stage.count > std::numeric_limits<size_t>::max() / sizeof(aks_task) ||
            stage.count > no_task - total) return AKS_POOL_INVALID;
        total += stage.count;
        for (uint64_t i = 0; i < stage.count; ++i)
            if (!stage.tasks[i].function) return AKS_POOL_INVALID;
    }
    try {
        std::lock_guard<std::mutex> guard(pool->gate);
        if(pool->closed) return AKS_POOL_INVALID;
        if(!total) return AKS_POOL_OK;
        active_submission submission(pool,workers,lease);
        return team(pool,caller_only?1:workers,result,[&](unsigned lane,unsigned width,aks_pool_result &slot){
            uint64_t offset=0;
            for(uint64_t i=0;i<count;++i) {
                run_stage(pool,stages[i],offset,lane,width,slot);
                offset+=stages[i].count;
                if(i+1<count) {
#pragma omp barrier
                }
            }
        }, caller_only?workers:0);
    } catch(...) { return AKS_POOL_INTERNAL; }
}


extern "C" int aks_pool_cancel(aks_pool *pool) {
    if (!pool) return -AKS_POOL_INVALID;
    if (pool->pid != getpid()) return -AKS_POOL_FORKED;
    const uint64_t lease = pool->lease;
    pool = pool_root(pool);
    std::lock_guard<std::mutex> lock(pool->mutex);
    if (pool->closed) return -AKS_POOL_INVALID;
    if (!pool->active || (lease && lease != pool->active_lease)) return 0;
    pool->cancelled = true;
    pool->stop = true;

    return 1;
}


extern "C" int aks_graph_create(const aks_graph_node *nodes, uint64_t count, aks_graph **output) {
    if (!output) return AKS_POOL_INVALID;
    *output = nullptr;
    if ((!nodes && count) || count > std::numeric_limits<size_t>::max() / sizeof(aks_graph_node))
        return AKS_POOL_INVALID;
    try {
        std::unique_ptr<aks_graph> graph(new aks_graph);
        graph->offsets.push_back(0);
        std::vector<uint64_t> indegree(count);
        graph->parents.resize(count);
        std::vector<std::vector<uint64_t>> successors(count);
        uint64_t total = 0;
        for (uint64_t i = 0; i < count; ++i) {
            const auto &node = nodes[i];
            if ((!node.tasks && node.count) || (!node.dependencies && node.dependency_count) ||
                node.count > std::numeric_limits<size_t>::max() / sizeof(aks_task) - total ||
                node.dependency_count > count) return AKS_POOL_INVALID;
            total += node.count;
            std::vector<uint64_t> dependencies;
            for (uint64_t j = 0; j < node.dependency_count; ++j) {
                auto parent = node.dependencies[j];
                if (parent >= count || parent == i) return AKS_POOL_INVALID;
                dependencies.push_back(parent);
            }
            std::sort(dependencies.begin(), dependencies.end());
            if (std::adjacent_find(dependencies.begin(), dependencies.end()) != dependencies.end())
                return AKS_POOL_INVALID;
            for (auto parent : dependencies) successors[parent].push_back(i);
            indegree[i] = dependencies.size();
            graph->parents[i] = std::move(dependencies);
            for (uint64_t j = 0; j < node.count; ++j) {
                if (!node.tasks[j].function) return AKS_POOL_INVALID;
                graph->tasks.push_back(node.tasks[j]);

            }
            graph->offsets.push_back(total);
        }
        auto remaining = indegree;
        std::vector<uint64_t> ordered;
        for (uint64_t i = 0; i < count; ++i) if (!remaining[i]) ordered.push_back(i);
        for (size_t i = 0; i < ordered.size(); ++i)
            for (auto next : successors[ordered[i]]) if (--remaining[next] == 0) ordered.push_back(next);
        if (ordered.size() != count) return AKS_POOL_INVALID;
        for (size_t i = 1; i < ordered.size(); ++i) {
            const auto &parents = graph->parents[ordered[i]];
            if (!std::binary_search(parents.begin(), parents.end(), ordered[i-1])) {
                graph->tokens.resize(2 * count);
                break;
            }
        }
        if (graph->tokens.empty()) graph->parents.clear();
        graph->order=std::move(ordered);
        *output = graph.release();
        return AKS_POOL_OK;
    } catch (...) { return AKS_POOL_INTERNAL; }
}

static int create_grid(const aks_grid_stage *stages, uint64_t stage_count,
        const uint64_t *shape, uint32_t rank, uint64_t slots, aks_graph **output) {
    if (!output) return AKS_POOL_INVALID;
    *output = nullptr;
    uint64_t count;
    int status = aks_detail::grid_extent(stages, stage_count, shape, rank, slots, count);
    if (status) return status;
    try {
        std::unique_ptr<aks_graph> graph(new aks_graph);
        graph->grid = std::make_unique<grid_program>(stages, stage_count, shape, rank, count, slots);
        *output = graph.release();
        return AKS_POOL_OK;
    } catch (...) { return AKS_POOL_INTERNAL; }
}

extern "C" int aks_grid_create(const aks_grid_stage *stages, uint64_t stage_count,
        const uint64_t *shape, uint32_t rank, aks_graph **output) {
    return create_grid(stages, stage_count, shape, rank, 0, output);
}
extern "C" int aks_grid_prepare_host(aks_graph *graph,uint32_t workers) {
    if (!graph || !graph->grid || !workers) return AKS_POOL_INVALID;
    if (graph->pid!=getpid()) return AKS_POOL_FORKED;
    try {
        graph->grid->prepare_host(workers);
        graph->host_workers=workers;
        return AKS_POOL_OK;
    } catch (...) { return AKS_POOL_INTERNAL; }
}
extern "C" int aks_grid_set_partition(aks_graph *graph, aks_grid_partition_fn fn) {
    if (!graph || !graph->grid) return AKS_POOL_INVALID;
    if (graph->pid != getpid()) return AKS_POOL_FORKED;
    std::lock_guard<std::mutex> guard(graph->gate);
    try { return graph->grid->set_partition(fn) ? AKS_POOL_OK : AKS_POOL_INVALID; }
    catch (...) { return AKS_POOL_INTERNAL; }
}
extern "C" int aks_grid_run_host_worker(aks_graph *graph,uint32_t lane,uint32_t workers,aks_pool_result *result) {
    if (!graph || !graph->grid || !result || workers>graph->host_workers) return AKS_POOL_INVALID;
    *result={0,no_task,0};
    return graph->grid->host_worker(lane,workers,*result);
}

extern "C" int aks_grid_create_slots(const aks_grid_stage *stages, uint64_t stage_count,
        const uint64_t *shape, uint32_t rank, uint64_t slots, aks_graph **output) {
    if (!slots) { if (output) *output = nullptr; return AKS_POOL_INVALID; }
    return create_grid(stages, stage_count, shape, rank, slots, output);
}

// Internal constructor for compiler-proven independent rectangular programs.
// Storage, diagnostics and coordinate arguments use the original logical index.
extern "C" int aks_grid_create_grouped_rows(const aks_grid_stage *stages, uint64_t stage_count,
        const uint64_t *shape, uint32_t rank, uint64_t slots, uint64_t group, aks_graph **output) {
    if (!shape || rank != 2 || slots != 1 || group < 2 || group > shape[0]) {
        if (output) *output = nullptr;
        return AKS_POOL_INVALID;
    }
    const int status = create_grid(stages, stage_count, shape, rank, slots, output);
    if (!status) (*output)->grid->group_rows(group);
    return status;
}


static int run_graph(aks_pool *pool, aks_graph *graph, aks_pool_result *result,
                     const aks_task *binding = nullptr, uint64_t binding_count = 0, bool rebind = false) {
    if (!pool || !graph || !result) return AKS_POOL_INVALID;
    *result = {0, no_task, 0};
    if (pool->pid != getpid() || graph->pid != getpid()) return AKS_POOL_FORKED;
    if (worker_pool) return AKS_POOL_REENTRANT;
    const uint32_t budget = static_cast<uint32_t>(pool->info.size());
    const uint32_t workers = graph->grid ? std::max(1u,graph->grid->range_workers(budget)) : budget;
    const uint64_t lease = pool->lease;
    pool = pool_root(pool);
    try {
        // Acquire both ownership gates without a cross-pool/graph lock order.
        std::unique_lock<std::mutex> submission(pool->gate, std::defer_lock);
        std::unique_lock<std::mutex> ownership(graph->gate, std::defer_lock);
        std::lock(submission, ownership);
        if (pool->closed) return AKS_POOL_INVALID;
        if (rebind && (!graph->grid || !graph->grid->rebind(binding, binding_count))) return AKS_POOL_INVALID;
        struct clear_on_return {
            grid_program *grid;
            ~clear_on_return() { if (grid) grid->clear_binding(); }
        } clear{rebind ? graph->grid.get() : nullptr};
        if (graph->grid && !graph->grid->is_bound()) return AKS_POOL_INVALID;
        if (!graph->total()) return AKS_POOL_OK;
        if (graph->grid) graph->grid->prepare_host(workers);
        active_submission active(pool, workers, lease);
        return team(pool,workers,result,[&](unsigned lane,unsigned width,aks_pool_result &slot){
            run_graph_lane(pool,graph,0,lane,width,slot);
        });
    } catch(...) { return AKS_POOL_INTERNAL; }
}


extern "C" int aks_pool_run_graph(aks_pool *pool, aks_graph *graph, aks_pool_result *result) {
    return run_graph(pool, graph, result);
}

extern "C" int aks_pool_run_grid_bound(aks_pool *pool, aks_graph *graph,
        const aks_task *tasks, uint64_t count, aks_pool_result *result) {
    return run_graph(pool, graph, result, tasks, count, true);
}

struct aks_graph_sequence {
    pid_t pid = getpid();
    std::mutex gate;
    std::vector<aks_graph *> graphs, lock_order;
    compiled_walk walk;
};

static int set_walk(aks_graph_sequence *seq, range_walk fn, uint64_t row_group, bool direct,
                    bool streaming_vectors_only = false, void *scoped_stage = nullptr, void *stream_cancel = nullptr) {
    if (!seq || !fn || !row_group || row_group > INT32_MAX) return AKS_POOL_INVALID;
    if (seq->pid != getpid()) return AKS_POOL_FORKED;
    if (worker_pool) return AKS_POOL_REENTRANT;
    try {
        std::lock_guard<std::mutex> lock(seq->gate);
        size_t count = 0;
        for (auto *g : seq->graphs) {
            if (!g->grid || g->grid->stage_count() > SIZE_MAX - count) return AKS_POOL_INVALID;
            count += g->grid->stage_count();
        }
        seq->walk.stages.resize(count);
        seq->walk.function = fn;
        seq->walk.direct = direct;
        seq->walk.streaming_vectors_only = streaming_vectors_only;
        seq->walk.scoped_stage = scoped_stage;
        seq->walk.stream_cancel = stream_cancel;
        seq->walk.row_group = row_group;
        return AKS_POOL_OK;
    } catch (...) { return AKS_POOL_INTERNAL; }
}

extern "C" int aks_graph_sequence_set_walk(aks_graph_sequence *seq, range_walk fn, uint64_t row_group) {
    return set_walk(seq, fn, row_group, false);
}

extern "C" int aks_graph_sequence_set_direct_walk(aks_graph_sequence *seq, range_walk fn, uint64_t row_group) {
    return set_walk(seq, fn, row_group, true);
}

extern "C" int aks_graph_sequence_set_streaming_walk(aks_graph_sequence *seq, range_walk fn, uint64_t row_group) {
    return set_walk(seq, fn, row_group, true, true);
}

#if defined(__aarch64__) && defined(__clang__) && __clang_major__ >= 17
extern "C" int aks_graph_sequence_set_scoped_walk(aks_graph_sequence *seq, range_walk fn,
        uint64_t row_group, void *compute) {
    if (!compute) return AKS_POOL_INVALID;
    return set_walk(seq, fn, row_group, true, true, compute, reinterpret_cast<void *>(&aks_pool::stream_cancelled));
}
extern "C" int aks_graph_sequence_set_preserved_walk(aks_graph_sequence *seq, range_walk fn,
        uint64_t row_group, void *compute) {
    if (!compute) return AKS_POOL_INVALID;
    return set_walk(seq, fn, row_group, true, true, compute, reinterpret_cast<void *>(&aks_pool::preserved_cancel));
}
#endif

extern "C" int aks_graph_sequence_create(aks_graph *const *graphs, uint64_t count,
        aks_graph_sequence **output) {
    if (!output) return AKS_POOL_INVALID;
    *output = nullptr;
    if ((!graphs && count) || count > SIZE_MAX / sizeof(aks_graph *)) return AKS_POOL_INVALID;
    try {
        std::unique_ptr<aks_graph_sequence> sequence(new aks_graph_sequence);
        uint64_t total = 0;
        for (uint64_t i = 0; i < count; ++i) {
            if (!graphs[i]) return AKS_POOL_INVALID;
            if (graphs[i]->pid != getpid()) return AKS_POOL_FORKED;
            if (graphs[i]->total() > UINT64_MAX - total) return AKS_POOL_INVALID;
            total += graphs[i]->total();
            sequence->graphs.push_back(graphs[i]);
        }
        sequence->lock_order = sequence->graphs;
        std::sort(sequence->lock_order.begin(), sequence->lock_order.end(), std::less<aks_graph *>());
        if (std::adjacent_find(sequence->lock_order.begin(), sequence->lock_order.end()) !=
                sequence->lock_order.end()) return AKS_POOL_INVALID;
        *output = sequence.release();
        return AKS_POOL_OK;
    } catch (...) { return AKS_POOL_INTERNAL; }
}

extern "C" int aks_graph_sequence_destroy(aks_graph_sequence *sequence) {
    if (!sequence) return AKS_POOL_INVALID;
    if (sequence->pid != getpid()) return AKS_POOL_FORKED;
    if (worker_pool) return AKS_POOL_REENTRANT;
    delete sequence;
    return AKS_POOL_OK;
}


static int run_graph_sequence(aks_pool *pool, aks_graph_sequence *sequence,
        const aks_grid_binding *bindings, uint64_t count, bool rebind, aks_pool_result *result) {
    if (!pool || !sequence || !result) return AKS_POOL_INVALID;
    *result = {0, no_task, 0};
    const pid_t pid = getpid();
    if (pool->pid != pid || sequence->pid != pid) return AKS_POOL_FORKED;
    if (worker_pool) return AKS_POOL_REENTRANT;
    if (rebind && (count != sequence->graphs.size() || (count && !bindings))) return AKS_POOL_INVALID;
    const uint32_t budget = static_cast<uint32_t>(pool->info.size());
    const uint64_t lease = pool->lease;
    pool = pool_root(pool);
    try {
        std::lock_guard<std::mutex> ownership(sequence->gate);
        std::unique_lock<std::mutex> submission(pool->gate);
        if (pool->closed) return AKS_POOL_INVALID;
        // Stable ordering also permits overlapping sequences on different pools.
        // Ordinary graph submission uses std::lock and never waits while holding
        // an opposing pool/graph lock pair.
        struct graph_locks {
            const std::vector<aks_graph *> &graphs;
            size_t acquired = 0;
            ~graph_locks() { while (acquired) graphs[--acquired]->gate.unlock(); }
        } locks{sequence->lock_order};
        for (auto *graph : locks.graphs) { graph->gate.lock(); ++locks.acquired; }
        for (size_t i = 0; i < sequence->graphs.size(); ++i) {
            auto *graph = sequence->graphs[i];
            if (rebind && (bindings[i].tasks || bindings[i].count)) {
                if (!graph->grid || !graph->grid->valid_binding(bindings[i].tasks, bindings[i].count))
                    return AKS_POOL_INVALID;
            } else if (graph->grid && !graph->grid->is_bound()) return AKS_POOL_INVALID;
        }
        struct clear_bindings {
            const std::vector<aks_graph *> &graphs;
            const aks_grid_binding *bindings;
            ~clear_bindings() {
                if (bindings) for (size_t i = 0; i < graphs.size(); ++i)
                    if (bindings[i].tasks) graphs[i]->grid->clear_binding();
            }
        } clear{sequence->graphs, rebind ? bindings : nullptr};
        if (rebind) for (size_t i = 0; i < sequence->graphs.size(); ++i)
            if (bindings[i].tasks) sequence->graphs[i]->grid->rebind(bindings[i].tasks, bindings[i].count);
        const bool compiled=budget==1 && sequence->walk.function;
        if(compiled) {
            auto &walk=sequence->walk;
            size_t first=0;
            for(auto *g:sequence->graphs) {
                g->grid->copy_templates(walk.stages.data()+first);
                first+=g->grid->stage_count();
            }
            walk.pool=pool;
            walk.result={0,no_task,0};
        } else {
            for(auto *g:sequence->graphs) if(g->grid) g->grid->prepare_host(budget);
        }
        active_submission active(pool,budget,lease);
        int code=team(pool,budget,result,[&](unsigned lane,unsigned width,aks_pool_result &slot){
            if(compiled) {
                aks_pool::execute_walk(sequence->walk);
                slot=sequence->walk.result;
            } else {
                uint64_t offset=0;
                for(size_t i=0; i<sequence->graphs.size(); ++i) {
                    auto *g=sequence->graphs[i];
                    run_graph_lane(pool,g,offset,lane,width,slot);
                    offset+=g->total();
                    if (i+1 < sequence->graphs.size()) {
#pragma omp barrier
                    }
                }
            }
        });
        if(compiled) {
            auto &walk=sequence->walk;
            walk.pool=nullptr;
            std::fill(walk.stages.begin(),walk.stages.end(),aks_task{});
            if(!code && walk.status) return AKS_POOL_INTERNAL;
        }
        return code;
    } catch(...) { return AKS_POOL_INTERNAL; }
}


extern "C" int aks_pool_run_graph_sequence(aks_pool *pool, aks_graph_sequence *sequence,
        aks_pool_result *result) {
    return run_graph_sequence(pool, sequence, nullptr, 0, false, result);
}

extern "C" int aks_pool_run_graph_sequence_bound(aks_pool *pool, aks_graph_sequence *sequence,
        const aks_grid_binding *bindings, uint64_t count, aks_pool_result *result) {
    return run_graph_sequence(pool, sequence, bindings, count, true, result);
}

extern "C" int aks_loop_create(const aks_loop_node *nodes, uint64_t count, uint32_t axes, aks_loop **output) {
    if (!output) return AKS_POOL_INVALID;
    *output = nullptr;
    try {
        *output = new aks_loop(nodes, count, axes);
        return AKS_POOL_OK;
    } catch (const std::invalid_argument &) { return AKS_POOL_INVALID; }
    catch (...) { return AKS_POOL_INTERNAL; }
}


extern "C" int aks_pool_run_loop(aks_pool *pool, aks_loop *loop, aks_pool_result *result) {
    if (!pool || !loop || !result) return AKS_POOL_INVALID;
    *result = {0, no_task, 0};
    if (pool->pid != getpid() || loop->pid != getpid()) return AKS_POOL_FORKED;
    if (worker_pool) return AKS_POOL_REENTRANT;
    const uint32_t workers = static_cast<uint32_t>(pool->info.size());
    const uint64_t lease = pool->lease;
    pool = pool_root(pool);
    try {
        std::unique_lock<std::mutex> submission(pool->gate, std::defer_lock);
        std::unique_lock<std::mutex> ownership(loop->gate, std::defer_lock);
        std::lock(submission, ownership);
        if (pool->closed) return AKS_POOL_INVALID;
        if (!loop->program.total()) return AKS_POOL_OK;
        active_submission active(pool,workers,lease);
        loop->program.reset();
        aks_stage stage{};
        bool next=false;
        return team(pool,workers,result,[&](unsigned lane,unsigned width,aks_pool_result &slot){
            uint64_t offset=0;
            for(;;) {
#pragma omp single
                next=!pool->stop.load() && loop->program.next(stage);
                if(!next) break;
                run_stage(pool,stage,offset,lane,width,slot);
                offset+=stage.count;
#pragma omp barrier
            }
        });
    } catch(...) {return AKS_POOL_INTERNAL;}
}

extern "C" int aks_loop_destroy(aks_loop *loop) {
    if (!loop) return AKS_POOL_OK;
    if (loop->pid != getpid()) return AKS_POOL_FORKED;
    if (worker_pool) return AKS_POOL_REENTRANT;
    delete loop;
    return AKS_POOL_OK;
}

static int run_loop_region(void **, void **, const int64_t *, void *workspace) {
    auto *loop = static_cast<aks_loop *>(workspace);
    if (!worker_pool || !loop || loop->pid != getpid()) return AKS_POOL_INVALID;
    std::lock_guard<std::mutex> ownership(loop->gate);
    loop->program.reset();
    aks_stage stage{};
    while (!worker_pool->stop.load() && loop->program.next(stage)) {
        for (uint64_t i=0; i<stage.count && !worker_pool->stop.load(); ++i) {
            const auto &task=stage.tasks[i];
            const int status=task.function(task.inputs, task.outputs, task.strides, task.workspace);
            if (status) return status;
        }
    }
    return 0;
}

extern "C" int aks_loop_region_task(aks_loop *loop, aks_task *task) {
    if (!loop || !task) return AKS_POOL_INVALID;
    if (loop->pid != getpid()) return AKS_POOL_FORKED;
    if (!loop->program.serial()) return AKS_POOL_INVALID;
    *task = {run_loop_region, nullptr, nullptr, nullptr, loop};
    return AKS_POOL_OK;
}

extern "C" int aks_graph_destroy(aks_graph *graph) {
    if (!graph) return AKS_POOL_OK;
    if (graph->pid != getpid()) return AKS_POOL_FORKED;
    if (worker_pool) return AKS_POOL_REENTRANT;
    delete graph;
    return AKS_POOL_OK;
}

extern "C" int aks_pool_worker(aks_pool *pool, uint32_t index, aks_worker_info *info) {
    if (!pool || !info || index >= pool->info.size()) return AKS_POOL_INVALID;
    if (pool->pid != getpid()) return AKS_POOL_FORKED;
    if (pool_root(pool)->closed) return AKS_POOL_INVALID;
    *info = pool->info[index];
    info->tid = pool_root(pool)->slots[index].tid.load(std::memory_order_relaxed);
    return AKS_POOL_OK;
}

extern "C" int aks_pool_destroy(aks_pool *pool) {
    if (!pool) return AKS_POOL_OK;
    if (pool->pid != getpid()) return AKS_POOL_FORKED;
    if (worker_pool) return AKS_POOL_REENTRANT;
    if (pool->parent) { delete pool; return AKS_POOL_OK; }
    if (pool->trace_owner || pool->closed.exchange(true)) return AKS_POOL_INVALID;

    if (--pool->references == 0) delete pool;
    return AKS_POOL_OK;
}

extern "C" int aks_pool_trace_begin(aks_pool *pool, uint64_t capacity) {
    if (!pool || !capacity || capacity > 1000000) return AKS_POOL_INVALID;
    if (pool->pid != getpid()) return AKS_POOL_FORKED;
    if (worker_pool) return AKS_POOL_REENTRANT;
    pool = pool_root(pool);
    try {
        std::lock_guard<std::mutex> submission(pool->gate);
        if (pool->closed || pool->trace_owner) return AKS_POOL_INVALID;
        pool->trace_records.resize(capacity);
        pool->trace_next = 0;
        pool->trace_submission = 0;
        pool->trace_start = pool->now();
        pool->trace_owner = syscall(SYS_gettid);
        return AKS_POOL_OK;
    } catch (...) { return AKS_POOL_INTERNAL; }
}

extern "C" int aks_pool_trace_end(aks_pool *pool, aks_pool_trace_record *records,
                                    uint64_t capacity, aks_pool_trace_summary *summary) {
    if (!pool || !records || !summary) return AKS_POOL_INVALID;
    if (pool->pid != getpid()) return AKS_POOL_FORKED;
    if (worker_pool) return AKS_POOL_REENTRANT;
    pool = pool_root(pool);
    try {
        std::lock_guard<std::mutex> submission(pool->gate);
        if (pool->closed || pool->trace_owner != syscall(SYS_gettid) || capacity < pool->trace_records.size())
            return AKS_POOL_INVALID;
        const auto attempted = pool->trace_next.load();
        const auto count = std::min<uint64_t>(attempted, pool->trace_records.size());
        *summary = {count, attempted - count, pool->trace_submission, pool->trace_start, pool->now()};
        std::copy_n(pool->trace_records.data(), count, records);
        std::vector<aks_pool_trace_record>().swap(pool->trace_records);
        pool->trace_owner = 0;
        return AKS_POOL_OK;
    } catch (...) { return AKS_POOL_INTERNAL; }
}

extern "C" int aks_pool_has_static_participant(void) { return 1; }

// Distinguish compiler-free OpenMP deployments from older libraries that
// expose the same task ABI but allocate a private worker team at open.
extern "C" unsigned aks_openmp_execution_abi(void) { return 1; }
