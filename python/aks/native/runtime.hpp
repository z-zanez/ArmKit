#pragma once
// C++17 host interface. Numerical code remains in the exported native bundle.
#include <aks/deployment.h>
#include <aks/grid_deployment.h>
#include <aks/choice.h>
#include <dlfcn.h>
#include <sched.h>
#include <algorithm>
#include <atomic>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace armkit {
class Error : public std::runtime_error {
public:
    int status;
    Error(int code, const std::string& message) : std::runtime_error(message), status(code) {}
};

// Selection respects current affinity and never widens the process budget.
// CPU selection does not place input/output/workspace pages in HBM or DDR.
inline std::vector<int32_t> single_numa_cpus(uint32_t workers) {
    if (!workers) return {};
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask))
        throw std::runtime_error("cannot read CPU affinity");
    std::map<int, std::vector<int32_t>> nodes;
    for (int cpu=0; cpu<CPU_SETSIZE; ++cpu) if (CPU_ISSET(cpu, &mask)) {
        const auto base = std::filesystem::path("/sys/devices/system/cpu") / ("cpu"+std::to_string(cpu));
        int node=-1;
        for (const auto& item : std::filesystem::directory_iterator(base)) {
            const auto name=item.path().filename().string();
            if (name.size()>4 && name.substr(0,4)=="node" &&
                name.find_first_not_of("0123456789",4)==std::string::npos) {
                if (node>=0) throw std::runtime_error("ambiguous CPU NUMA mapping");
                node=std::stoi(name.substr(4));
            }
        }
        if (node<0) throw std::runtime_error("missing CPU NUMA mapping");
        nodes[node].push_back(cpu);
    }
    for (auto& item : nodes) if (item.second.size()>=workers) {
        item.second.resize(workers); return item.second;
    }
    throw std::runtime_error("one NUMA node does not have enough allowed CPUs");
}

class TensorView {
    void* storage_;
    uint64_t bytes_, offset_;
    uint32_t dtype_;
    bool writable_;
    std::vector<int64_t> shape_, strides_;
public:
    TensorView(void* storage, uint64_t bytes, uint32_t dtype, std::vector<int64_t> shape,
               bool writable, uint64_t offset=0, std::vector<int64_t> strides={})
        : storage_(storage), bytes_(bytes), offset_(offset), dtype_(dtype), writable_(writable),
          shape_(std::move(shape)), strides_(std::move(strides)) {
        if (shape_.size()>UINT32_MAX || (!strides_.empty() && strides_.size()!=shape_.size()))
            throw std::invalid_argument("invalid tensor rank/strides");
    }
    aks_buffer descriptor() const {
        return {storage_, bytes_, offset_, dtype_, static_cast<uint32_t>(shape_.size()),
                shape_.data(), strides_.empty()?nullptr:strides_.data(), uint32_t(writable_)};
    }
};

namespace detail {
inline void check(int status, const char* message) {
    if (status!=AKS_NATIVE_OK) throw Error(status, message && *message ? message : "ArmKit native operation failed");
}
inline void merge_requirements(aks_execution_requirements& combined,const aks_execution_requirements& next) {
    if (next.abi!=AKS_EXECUTION_REQUIREMENTS_ABI || next.size!=sizeof(next))
        throw std::invalid_argument("unsupported execution requirements ABI");
    // Serial operators execute independently on the caller; they do not
    // configure or borrow workers from this context.
    if (!next.workers) return;
    for (auto length:{next.sve_bytes,next.sme_bytes})
        if (length && (length<16 || length>256 || length%16))
            throw std::invalid_argument("invalid execution vector length");
    if (next.header_sha256[64] || next.runtime_sha256[64] ||
        std::strlen(next.header_sha256)!=64 || std::strlen(next.runtime_sha256)!=64)
        throw std::invalid_argument("invalid execution runtime identity");
    auto merged=combined;
    if (!merged.workers) { combined=next; return; }
    if (merged.machine!=next.machine || std::strcmp(merged.header_sha256,next.header_sha256) ||
        std::strcmp(merged.runtime_sha256,next.runtime_sha256))
        throw std::invalid_argument("incompatible execution runtimes");
    auto length=[](uint32_t a,uint32_t b) {
        if(a && b && a!=b) throw std::invalid_argument("conflicting execution vector lengths");
        return a?a:b;
    };
    merged.sve_bytes=length(merged.sve_bytes,next.sve_bytes);
    merged.sme_bytes=length(merged.sme_bytes,next.sme_bytes);
    merged.hwcap|=next.hwcap; merged.hwcap2|=next.hwcap2;
    merged.workers=std::max(merged.workers,next.workers);
    combined=merged;
}
struct CallHandle {
    aks_native_prepared* ordinary=nullptr;
    aks_source_grid_call* grid=nullptr;
    aks_choice_prepared* choice=nullptr;
    explicit operator bool() const { return ordinary || grid || choice; }
};
struct State {
    void* library=nullptr;
    aks_native_operator* op=nullptr;
    aks_source_grid* grid=nullptr;
    aks_native_choice* choice=nullptr;
    bool is_grid=false;
    bool is_choice=false;
    std::shared_ptr<State> provider;
    aks_operator_contract contract{};
    decltype(&aks_native_tensor_contract) tensor=nullptr;
    decltype(&aks_native_open) open=nullptr;
    decltype(&aks_native_close) close=nullptr;
    decltype(&aks_native_prepare) prepare=nullptr;
    decltype(&aks_native_replay) replay=nullptr;
    decltype(&aks_native_release) release=nullptr;
    decltype(&aks_source_grid_open) grid_open=nullptr;
    decltype(&aks_source_grid_close) grid_close=nullptr;
    decltype(&aks_source_grid_prepare) grid_prepare=nullptr;
    decltype(&aks_source_grid_replay) grid_replay=nullptr;
    decltype(&aks_source_grid_release) grid_release=nullptr;
    decltype(&aks_source_grid_host_phases) grid_phases=nullptr;
    decltype(&aks_source_grid_host_extent) grid_extent=nullptr;
    decltype(&aks_source_grid_host_run_range) grid_range=nullptr;
    decltype(&aks_source_grid_host_rebind) grid_rebind=nullptr;
    decltype(&aks_source_grid_host_run_worker) grid_worker=nullptr;
    decltype(&aks_source_grid_host_worker_check) grid_check=nullptr;
    decltype(&aks_native_host_phases) phases=nullptr;
    decltype(&aks_native_host_extent) extent=nullptr;
    decltype(&aks_native_host_run_range) range=nullptr;
    decltype(&aks_native_host_run_worker) worker=nullptr;
    decltype(&aks_native_host_rebind) rebind=nullptr;
    decltype(&aks_native_host_worker_check) worker_check=nullptr;
    decltype(&aks_choice_open) choice_open=nullptr;
    decltype(&aks_choice_close) choice_close=nullptr;
    decltype(&aks_choice_prepare) choice_prepare=nullptr;
    decltype(&aks_choice_replay) choice_replay=nullptr;
    decltype(&aks_choice_release) choice_release=nullptr;
    decltype(&aks_choice_host_worker_check) choice_worker_check=nullptr;
    decltype(&aks_choice_host_binding) choice_binding=nullptr;
    int open_root(const std::string& root, const int32_t* cpus, uint32_t count,
                  char* error, size_t size) {
        if (is_choice) return choice_open(root.c_str(),cpus,count,&choice,error,size);
        return is_grid ? grid_open(root.c_str(),cpus,count,&grid,error,size)
                       : open(root.c_str(),cpus,count,&op,error,size);
    }
    int release_call(CallHandle call) {
        if (is_choice) return choice_release(call.choice);
        return is_grid ? grid_release(call.grid) : release(call.ordinary);
    }
    int replay_call(CallHandle call, aks_pool_result* result, char* error, size_t size) {
        if (is_choice) return choice_replay(call.choice,result,error,size);
        return is_grid ? grid_replay(call.grid,result,error,size) : replay(call.ordinary,result,error,size);
    }
    template<class F> F symbol(const char* name) {
        dlerror();
        auto address=dlsym(library,name);
        const char* error=dlerror();
        if (error || !address) throw std::runtime_error(error?error:name);
        return reinterpret_cast<F>(address);
    }
    ~State() {
        // A concurrent user during destruction violates external quiescence.
        // Never unload a library with a live runtime handle after BUSY/fork.
        if (op && close(op)!=AKS_NATIVE_OK) std::terminate();
        if (grid && grid_close(grid)!=AKS_NATIVE_OK) std::terminate();
        if (choice && choice_close(choice)!=AKS_NATIVE_OK) std::terminate();
        if (library) dlclose(library);
    }
};
inline std::vector<aks_buffer> descriptors(const std::vector<TensorView>& views) {
    if (views.size()>UINT32_MAX) throw std::invalid_argument("too many tensors");
    std::vector<aks_buffer> result;
    result.reserve(views.size());
    for (const auto& view:views) result.push_back(view.descriptor());
    return result;
}
}

class PreparedCall {
    std::shared_ptr<detail::State> state_;
    std::shared_ptr<std::vector<std::max_align_t>> workspace_;
    detail::CallHandle call_{};
    void* scratch_;
    uint64_t scratch_bytes_;
    friend class Operator;
    PreparedCall(std::shared_ptr<detail::State> state, detail::CallHandle call,
                 std::shared_ptr<std::vector<std::max_align_t>> workspace, void* scratch, uint64_t bytes)
        :state_(std::move(state)),workspace_(std::move(workspace)),call_(call),
         scratch_(scratch),scratch_bytes_(bytes) {}
public:
    PreparedCall(const PreparedCall&)=delete;
    PreparedCall& operator=(const PreparedCall&)=delete;
    PreparedCall(PreparedCall&& other) noexcept
        :state_(std::move(other.state_)),workspace_(std::move(other.workspace_)),call_(other.call_),
         scratch_(other.scratch_),scratch_bytes_(other.scratch_bytes_) { other.call_={}; }
    PreparedCall& operator=(PreparedCall&&)=delete;
    // Join all workers before changing storage. Supply inputs first, then outputs.
    void rebind(const std::vector<aks_storage_binding>& roots) const {
        if (!(call_.ordinary && state_->rebind) && !(call_.grid && state_->grid_rebind))
            throw std::logic_error("this prepared call does not support host storage rebinding");
        if (roots.size()>UINT32_MAX) throw std::length_error("too many storage bindings");
        char error[512]{};
        const auto count=static_cast<uint32_t>(roots.size());
        const int status=call_.grid
            ? state_->grid_rebind(call_.grid,roots.data(),count,scratch_,scratch_bytes_,error,sizeof(error))
            : state_->rebind(call_.ordinary,roots.data(),count,scratch_,scratch_bytes_,error,sizeof(error));
        detail::check(status,error);
    }
    uint32_t phases() const {
        if (!call_ || !(state_->grid_phases || state_->phases))
            throw std::logic_error("host execution requires an open_host operator");
        uint32_t count=0;
        const int status=state_->is_grid ? state_->grid_phases(call_.grid,&count)
                                         : state_->phases(call_.ordinary,&count);
        detail::check(status,"cannot read host phase count");
        return count;
    }
    aks_phase_extent extent(uint32_t phase) const {
        aks_phase_extent value{};
        int status=AKS_NATIVE_INVALID;
        if (call_.grid && state_->grid_extent) status=state_->grid_extent(call_.grid,phase,&value);
        else if (call_.ordinary && state_->extent) status=state_->extent(call_.ordinary,phase,&value);
        detail::check(status,"cannot read prepared phase extent");
        return value;
    }
    int run_range(uint32_t phase,uint32_t slot,uint64_t begin,uint64_t end,aks_pool_result& result) const noexcept {
        if (call_.grid && state_->grid_range) return state_->grid_range(call_.grid,phase,slot,begin,end,&result);
        if (call_.ordinary && state_->range) return state_->range(call_.ordinary,phase,slot,begin,end,&result);
        result={0,UINT64_MAX,0};
        return AKS_NATIVE_INVALID;
    }
    // A host team joins after each phase. Return statuses to the caller so an
    // error in one lane can be reported after the other lanes reach the join.
    int run_worker(uint32_t phase,uint32_t lane,uint32_t team,aks_pool_result& result) const noexcept {
        if (!call_) return AKS_NATIVE_INVALID;
        if (state_->grid_worker) return state_->grid_worker(call_.grid,phase,lane,team,&result);
        if (state_->worker) return state_->worker(call_.ordinary,phase,lane,team,&result);
        return AKS_NATIVE_INVALID;
    }
#ifdef _OPENMP
private:
    void run_team_phases(uint32_t count,std::atomic<int>& error) const noexcept {
        const auto lane=omp_get_thread_num(), team=omp_get_num_threads();
        for (uint32_t phase=0;phase<count;++phase) {
            if (!phase || error.load(std::memory_order_relaxed)==AKS_NATIVE_OK) {
                aks_pool_result result{};
                const int status=run_worker(phase,lane,team,result);
                if (status) {
                    int expected=AKS_NATIVE_OK;
                    error.compare_exchange_strong(expected,status,std::memory_order_relaxed);
                }
            }
            if (phase+1<count) {
                #pragma omp barrier
            }
        }
    }
public:
    // The caller establishes affinity and verifies each worker's target/VL.
    // Enter from outside the participating team, with that configuration active.
    void run_parallel(uint32_t workers) const {
        const auto count=phases();
        if (!workers || workers>std::max(1u,state_->contract.workers) || workers>INT32_MAX)
            throw std::invalid_argument("invalid host team width");
        if (!count) return;
        std::atomic<int> error{AKS_NATIVE_OK};
        #pragma omp parallel num_threads(workers)
        {
            run_team_phases(count,error);
        }
        detail::check(error.load(std::memory_order_relaxed),"host team execution failed");
    }
#endif
    ~PreparedCall() { if (call_ && state_->release_call(call_)!=AKS_NATIVE_OK) std::terminate(); }
    aks_pool_result operator()() const {
        if (!call_) throw std::logic_error("moved-from prepared call");
        char error[1024]{}; aks_pool_result result{};
        detail::check(state_->replay_call(call_,&result,error,sizeof(error)),error);
        return result;
    }
    void release() {
        if (call_) {
            detail::check(state_->release_call(call_),"cannot release prepared call");
            call_={}; workspace_.reset(); state_.reset();
        }
    }
};

class Operator {
    friend class ExecutionContext;
    std::shared_ptr<detail::State> state_;
    PreparedCall bind(const std::vector<TensorView>& inputs, const std::vector<TensorView>& outputs,
                      void* workspace, uint64_t bytes,
                      std::shared_ptr<std::vector<std::max_align_t>> owner) const {
        auto a=detail::descriptors(inputs), b=detail::descriptors(outputs);
        detail::CallHandle call{}; char error[1024]{};
        const int status=state_->is_choice
            ? state_->choice_prepare(state_->choice,a.data(),static_cast<uint32_t>(a.size()),
                b.data(),static_cast<uint32_t>(b.size()),workspace,bytes,&call.choice,error,sizeof(error))
            : state_->is_grid
            ? state_->grid_prepare(state_->grid,a.data(),static_cast<uint32_t>(a.size()),
                b.data(),static_cast<uint32_t>(b.size()),workspace,bytes,&call.grid,error,sizeof(error))
            : state_->prepare(state_->op,a.data(),static_cast<uint32_t>(a.size()),
                b.data(),static_cast<uint32_t>(b.size()),workspace,bytes,&call.ordinary,error,sizeof(error));
        detail::check(status,error);
        if (state_->choice_binding) {
            const int bound=state_->choice_binding(call.choice,&call.ordinary);
            if (bound) {
                state_->choice_release(call.choice);
                detail::check(bound,"cannot bind host choice");
            }
        }
        return PreparedCall(state_,call,std::move(owner),workspace,bytes);
    }
    struct LoadOnly {};
    Operator(const std::string& root, LoadOnly)
        :state_(std::make_shared<detail::State>()) {
        state_->is_grid=std::filesystem::is_regular_file(root+"/native-grid.json");
        state_->is_choice=std::filesystem::is_regular_file(root+"/choice.json");
        state_->library=dlopen((root+(state_->is_choice?"/runtime/choice.so":
            state_->is_grid?"/runtime/grid.so":"/runtime/operator.so")).c_str(),RTLD_NOW|RTLD_LOCAL);
        if (!state_->library) throw std::runtime_error(dlerror());
        if (state_->is_choice) {
            auto contract=state_->symbol<decltype(&aks_choice_get_contract)>("aks_choice_get_contract");
            state_->tensor=state_->symbol<decltype(&aks_choice_get_tensor)>("aks_choice_get_tensor");
            state_->choice_open=state_->symbol<decltype(&aks_choice_open)>("aks_choice_open");
            state_->choice_close=state_->symbol<decltype(&aks_choice_close)>("aks_choice_close");
            state_->choice_prepare=state_->symbol<decltype(&aks_choice_prepare)>("aks_choice_prepare");
            state_->choice_replay=state_->symbol<decltype(&aks_choice_replay)>("aks_choice_replay");
            state_->choice_release=state_->symbol<decltype(&aks_choice_release)>("aks_choice_release");
            aks_choice_contract value{};
            detail::check(contract(&value),"cannot read choice contract");
            if (value.abi!=1 || value.workers)
                throw std::runtime_error("Operator requires a serial choice export");
            state_->contract={AKS_DEPLOYMENT_ABI,value.inputs,value.outputs,0,value.workspace_bytes};
            return;
        }
        if (state_->is_grid) {
            auto contract=state_->symbol<decltype(&aks_source_grid_contract)>("aks_source_grid_contract");
            state_->tensor=state_->symbol<decltype(&aks_source_grid_tensor_contract)>("aks_source_grid_tensor_contract");
            state_->grid_open=state_->symbol<decltype(&aks_source_grid_open)>("aks_source_grid_open");
            state_->grid_close=state_->symbol<decltype(&aks_source_grid_close)>("aks_source_grid_close");
            state_->grid_prepare=state_->symbol<decltype(&aks_source_grid_prepare)>("aks_source_grid_prepare");
            state_->grid_replay=state_->symbol<decltype(&aks_source_grid_replay)>("aks_source_grid_replay");
            state_->grid_release=state_->symbol<decltype(&aks_source_grid_release)>("aks_source_grid_release");
            detail::check(contract(&state_->contract),"cannot read grid contract");
            if (state_->contract.abi!=AKS_DEPLOYMENT_ABI) throw std::runtime_error("unsupported ArmKit ABI");
            return;
        }
        auto contract=state_->symbol<decltype(&aks_native_contract)>("aks_native_contract");
        state_->tensor=state_->symbol<decltype(&aks_native_tensor_contract)>("aks_native_tensor_contract");
        state_->open=state_->symbol<decltype(&aks_native_open)>("aks_native_open");
        state_->close=state_->symbol<decltype(&aks_native_close)>("aks_native_close");
        state_->prepare=state_->symbol<decltype(&aks_native_prepare)>("aks_native_prepare");
        state_->replay=state_->symbol<decltype(&aks_native_replay)>("aks_native_replay");
        state_->release=state_->symbol<decltype(&aks_native_release)>("aks_native_release");
        detail::check(contract(&state_->contract),"cannot read operator contract");
        if (state_->contract.abi!=AKS_DEPLOYMENT_ABI) throw std::runtime_error("unsupported ArmKit ABI");
    }
public:
    static Operator open_host(const std::string& root) {
        Operator result(root,LoadOnly{});
        auto& state=*result.state_;
        char error[1024]{};
        if (state.is_grid) {
            state.grid_phases=state.symbol<decltype(state.grid_phases)>("aks_source_grid_host_phases");
            state.grid_extent=reinterpret_cast<decltype(state.grid_extent)>(dlsym(state.library,"aks_source_grid_host_extent"));
            state.grid_range=reinterpret_cast<decltype(state.grid_range)>(dlsym(state.library,"aks_source_grid_host_run_range"));
            state.grid_rebind=reinterpret_cast<decltype(state.grid_rebind)>(dlsym(state.library,"aks_source_grid_host_rebind"));
            state.grid_worker=state.symbol<decltype(state.grid_worker)>("aks_source_grid_host_run_worker");
            state.grid_check=state.symbol<decltype(state.grid_check)>("aks_source_grid_host_worker_check");
            auto open=state.symbol<decltype(&aks_source_grid_open_host)>("aks_source_grid_open_host");
            detail::check(open(root.c_str(),&state.grid,error,sizeof(error)),error);
        } else {
            state.phases=state.symbol<decltype(state.phases)>("aks_native_host_phases");
            state.extent=reinterpret_cast<decltype(state.extent)>(dlsym(state.library,"aks_native_host_extent"));
            state.range=reinterpret_cast<decltype(state.range)>(dlsym(state.library,"aks_native_host_run_range"));
            state.worker=state.symbol<decltype(state.worker)>("aks_native_host_run_worker");
            state.rebind=reinterpret_cast<decltype(state.rebind)>(dlsym(state.library,"aks_native_host_rebind"));
            state.worker_check=state.symbol<decltype(state.worker_check)>("aks_native_host_worker_check");
            if (state.is_choice) {
                state.choice_binding=state.symbol<decltype(state.choice_binding)>("aks_choice_host_binding");
                state.choice_worker_check=state.symbol<decltype(state.choice_worker_check)>("aks_choice_host_worker_check");
                auto open=state.symbol<decltype(&aks_choice_open_host)>("aks_choice_open_host");
                detail::check(open(root.c_str(),&state.choice,error,sizeof(error)),error);
            } else {
                auto open=state.symbol<decltype(&aks_native_open_host)>("aks_native_open_host");
                detail::check(open(root.c_str(),&state.op,error,sizeof(error)),error);
            }
        }
        return result;
    }
    // Check each participating host thread once, after binding it to its CPU.
    void check_worker() const {
        char error[1024]{};
        if (state_->grid_check) detail::check(state_->grid_check(state_->grid,error,sizeof(error)),error);
        else if (state_->choice_worker_check) detail::check(state_->choice_worker_check(state_->choice,error,sizeof(error)),error);
        else if (state_->worker_check) detail::check(state_->worker_check(state_->op,error,sizeof(error)),error);
        else throw std::logic_error("host worker checks require an open_host operator");
    }
    // Explicit CPUs let an outer C++/MPI application own placement. Empty
    // selects one NUMA for parallel exports; serial exports require none.
    explicit Operator(const std::string& root, std::vector<int32_t> cpus={}) : Operator(root,LoadOnly{}) {
        if (cpus.empty()) cpus=single_numa_cpus(state_->contract.workers);
        if (cpus.size()!=state_->contract.workers) throw std::invalid_argument("CPU count differs from compiled worker budget");
        char error[1024]{};
        const int status=state_->open_root(root,cpus.data(),static_cast<uint32_t>(cpus.size()),error,sizeof(error));
        detail::check(status,error);
    }
    // Reuse an ArmKit pool across operators. This does not attach to an
    // arbitrary OpenMP pool or permit simultaneous use of the shared workers.
    static Operator sharing(const std::string& root, const Operator& provider) {
        Operator result(root,LoadOnly{});
        if (result.state_->is_choice) return Operator(root);
        if (provider.state_->is_choice) throw std::invalid_argument("serial choice has no worker pool");
        char error[1024]{};
        if (result.state_->is_grid) {
            aks_native_executor_interface lease{};
            if (provider.state_->is_grid) {
                auto get=provider.state_->symbol<decltype(&aks_source_grid_get_executor)>("aks_source_grid_get_executor");
                detail::check(get(provider.state_->grid,result.contract().workers,&lease,error,sizeof(error)),error);
            } else {
                auto get=provider.state_->symbol<decltype(&aks_native_get_executor)>("aks_native_get_executor");
                detail::check(get(provider.state_->op,result.contract().workers,&lease,error,sizeof(error)),error);
            }
            auto open=result.state_->symbol<decltype(&aks_source_grid_open_shared)>("aks_source_grid_open_shared");
            detail::check(open(root.c_str(),&lease,&result.state_->grid,error,sizeof(error)),error);
        } else {
            aks_native_pool_interface lease{};
            if (provider.state_->is_grid) {
                auto get=provider.state_->symbol<decltype(&aks_source_grid_get_pool_view)>("aks_source_grid_get_pool_view");
                detail::check(get(provider.state_->grid,result.contract().workers,&lease,error,sizeof(error)),error);
            } else if (result.contract().workers==provider.contract().workers) {
                auto get=provider.state_->symbol<decltype(&aks_native_get_pool)>("aks_native_get_pool");
                detail::check(get(provider.state_->op,&lease,error,sizeof(error)),error);
            } else {
                auto get=provider.state_->symbol<decltype(&aks_native_get_pool_view)>("aks_native_get_pool_view");
                detail::check(get(provider.state_->op,result.contract().workers,&lease,error,sizeof(error)),error);
            }
            auto open=result.state_->symbol<decltype(&aks_native_open_shared)>("aks_native_open_shared");
            detail::check(open(root.c_str(),&lease,&result.state_->op,error,sizeof(error)),error);
        }
        result.state_->provider=provider.state_;
        return result;
    }
    const aks_operator_contract& contract() const { return state_->contract; }
    TensorView tensor(bool output, uint32_t index, void* storage, uint64_t bytes,
                      bool writable, uint64_t offset=0, std::vector<int64_t> strides={}) const {
        aks_tensor_contract t{};
        detail::check(state_->tensor(output,index,&t),"invalid tensor index");
        std::vector<int64_t> shape;
        if (t.rank) shape.assign(t.shape,t.shape+t.rank);
        return TensorView(storage,bytes,t.dtype,std::move(shape),writable,offset,std::move(strides));
    }
    TensorView input(uint32_t index, void* storage, uint64_t bytes, bool writable=false) const {
        return tensor(false,index,storage,bytes,writable);
    }
    TensorView input(uint32_t index, const void* storage, uint64_t bytes) const {
        return tensor(false,index,const_cast<void*>(storage),bytes,false);
    }
    TensorView output(uint32_t index, void* storage, uint64_t bytes) const {
        return tensor(true,index,storage,bytes,true);
    }
    PreparedCall prepare(const std::vector<TensorView>& inputs, const std::vector<TensorView>& outputs,
                         void* workspace, uint64_t bytes) const {
        return bind(inputs,outputs,workspace,bytes,{});
    }
    PreparedCall prepare(const std::vector<TensorView>& inputs, const std::vector<TensorView>& outputs) const {
        const auto bytes=state_->contract.workspace_bytes;
        constexpr auto unit=sizeof(std::max_align_t);
        if (bytes>std::numeric_limits<size_t>::max()-(unit-1)) throw std::length_error("workspace too large");
        auto workspace=std::make_shared<std::vector<std::max_align_t>>((bytes+unit-1)/unit);
        return bind(inputs,outputs,workspace->data(),bytes,workspace);
    }
};

// Declare the participating compiled exports once. Their worker requirements
// determine one NUMA pool before execution; no workload has to configure the
// pool for another. The caller still orders operator calls/data dependencies.
class ExecutionContext {
    std::vector<Operator> operators_;
    aks_execution_requirements requirements_{};
public:
    explicit ExecutionContext(const std::vector<std::string>& roots,std::vector<int32_t> cpus={}) {
        if (roots.empty()) throw std::invalid_argument("execution context requires exports");
        requirements_.abi=AKS_EXECUTION_REQUIREMENTS_ABI; requirements_.size=sizeof(requirements_);
        operators_.reserve(roots.size()); size_t anchor=0;
        for (size_t i=0;i<roots.size();++i) {
            operators_.push_back(Operator(roots[i],Operator::LoadOnly{}));
            auto& op=operators_.back(); aks_execution_requirements next{};
            if (op.state_->is_choice) {
                next.abi=AKS_EXECUTION_REQUIREMENTS_ABI; next.size=sizeof(next);
            } else if (op.state_->is_grid) {
                auto get=op.state_->symbol<decltype(&aks_source_grid_requirements)>("aks_source_grid_requirements");
                detail::check(get(&next),"cannot read grid execution requirements");
            } else {
                auto get=op.state_->symbol<decltype(&aks_native_requirements)>("aks_native_requirements");
                detail::check(get(&next),"cannot read operator execution requirements");
            }
            if (next.workers!=op.contract().workers)
                throw std::invalid_argument("execution worker budget differs from export");
            if (next.workers>requirements_.workers) anchor=i;
            detail::merge_requirements(requirements_,next);
        }
        if (cpus.empty()) cpus=single_numa_cpus(requirements_.workers);
        if (cpus.size()!=requirements_.workers)
            throw std::invalid_argument("CPU count differs from execution worker budget");
        char error[1024]{};
        if (requirements_.workers) {
            auto& state=*operators_[anchor].state_;
            int status;
            if (state.is_grid) {
                auto open=state.symbol<decltype(&aks_source_grid_open_configured)>("aks_source_grid_open_configured");
                status=open(roots[anchor].c_str(),cpus.data(),cpus.size(),&requirements_,&state.grid,error,sizeof(error));
            } else {
                auto open=state.symbol<decltype(&aks_native_open_configured)>("aks_native_open_configured");
                status=open(roots[anchor].c_str(),cpus.data(),cpus.size(),&requirements_,&state.op,error,sizeof(error));
            }
            detail::check(status,error);
        }
        for (size_t i=0;i<roots.size();++i) {
            auto& op=operators_[i]; auto& state=*op.state_;
            if (!op.contract().workers) {
                const int status=state.open_root(roots[i],nullptr,0,error,sizeof(error));
                detail::check(status,error);
            } else if (i!=anchor) op=Operator::sharing(roots[i],operators_[anchor]);
        }
    }
    size_t size() const { return operators_.size(); }
    uint32_t workers() const { return requirements_.workers; }
    const aks_execution_requirements& requirements() const { return requirements_; }
    const Operator& at(size_t index) const { return operators_.at(index); }
};
} // namespace armkit
