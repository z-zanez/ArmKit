#include <armkit/runtime.hpp>
#ifdef ARMKIT_CMAKE_ENTRY
#include <gridop.hpp>
#endif
#include <cstring>
#include <fstream>
#include <iostream>
#include <cstdlib>
#include <dirent.h>

static int threads() {
    auto *dir=opendir("/proc/self/task");
    if (!dir) throw std::runtime_error("cannot inspect worker count");
    int count=0;
    while (auto *entry=readdir(dir)) if (entry->d_name[0]!='.') ++count;
    closedir(dir); return count;
}

static void check(bool value,const std::string& message) {
    if (!value) throw std::runtime_error(message);
}
struct Value {
    std::vector<unsigned char> bytes;
    uint64_t size=0,offset=0;
    uint32_t dtype=0;
    std::vector<int64_t> shape,strides;
    armkit::TensorView view(bool writable=true) {
        return {bytes.data()+64,size,dtype,shape,writable,offset,strides};
    }
    void load(const std::string& path) {
        std::ifstream f(path,std::ios::binary);
        check(bool(f),path); f.read(reinterpret_cast<char*>(bytes.data()+64),size);
        check(static_cast<uint64_t>(f.gcount())==size,"input length");
    }
    void compare(const std::string& path) {
        std::ifstream f(path,std::ios::binary); check(bool(f),path);
        std::vector<unsigned char> expected(size);
        f.read(reinterpret_cast<char*>(expected.data()),size);
        check(static_cast<uint64_t>(f.gcount())==size,"reference length");
        check(!size || !std::memcmp(expected.data(),bytes.data()+64,size),"values differ: "+path);
        for (size_t i=0;i<64;++i) check(bytes[i]==173 && bytes[bytes.size()-1-i]==173,"tensor guard");
    }
};
int main(int argc,char** argv) { try {
    check(argc>=4,"bundle fixture cpus required");
    const std::string bundle=argv[1],root=argv[2];
    std::vector<int32_t> cpus;
    for(int i=3;i<argc;++i) if(std::string(argv[i])!="empty") cpus.push_back(std::stoi(argv[i]));
    std::unique_ptr<armkit::Operator> owner,op;
    std::unique_ptr<armkit::ExecutionContext> context;
#ifdef ARMKIT_TEST_COLLECTIVE
    op=std::make_unique<armkit::Operator>(armkit::Operator::open_host(bundle));
#else
    if (const auto *provider=std::getenv("ARMKIT_TEST_CONTEXT")) {
        const auto count=threads();
        context=std::make_unique<armkit::ExecutionContext>(std::vector<std::string>{provider,bundle},cpus);
        op=std::make_unique<armkit::Operator>(context->at(1));
        check(threads()==count+int(context->workers()),"context worker count");
    } else if (const auto *provider=std::getenv("ARMKIT_TEST_PROVIDER")) {
        owner=std::make_unique<armkit::Operator>(provider,cpus);
        const auto count=threads();
        op=std::make_unique<armkit::Operator>(armkit::Operator::sharing(bundle,*owner));
        check(threads()==count,"attachment creates workers");
    } else op=std::make_unique<armkit::Operator>(bundle,cpus);
#endif
    const auto contract=op->contract();
#ifdef ARMKIT_CMAKE_ENTRY
    check(armkit::generated::gridop_inputs.size()==contract.inputs,"generated input metadata");
#endif
    std::ifstream description(root+"/io.txt");
    std::vector<Value> values(contract.inputs+contract.outputs);
    std::vector<armkit::TensorView> inputs,outputs;
    for(size_t i=0;i<values.size();++i) {
        auto& v=values[i]; uint32_t rank;
        description>>v.dtype>>rank>>v.size>>v.offset;
        v.shape.resize(rank); v.strides.resize(rank);
        for(auto& x:v.shape) description>>x;
        for(auto& x:v.strides) description>>x;
        check(bool(description),"invalid buffer metadata");
        v.bytes.assign(v.size+128,173);
        (i<contract.inputs?inputs:outputs).push_back(v.view());
    }
    std::vector<unsigned char> workspace(contract.workspace_bytes+128,173);
    if (contract.workspace_bytes) {
        bool rejected=false;
        try { auto invalid=op->prepare(inputs,outputs,workspace.data()+64,contract.workspace_bytes-1); }
        catch(const armkit::Error& e) { rejected=e.status==AKS_NATIVE_INVALID; }
        check(rejected,"short workspace accepted");
    }
    if (!outputs.empty()) {
        auto readonly=outputs;
        readonly[0]=values[contract.inputs].view(false);
        bool rejected=false;
        try { auto invalid=op->prepare(inputs,readonly); }
        catch(const armkit::Error& e) { rejected=e.status==AKS_NATIVE_INVALID; }
        check(rejected,"readonly output accepted");
    }
    auto original=op->prepare(inputs,outputs,workspace.data()+64,contract.workspace_bytes);
    auto call=std::move(original);
    bool moved_rejected=false;
    try { original(); } catch(const std::logic_error&) { moved_rejected=true; }
    check(moved_rejected,"moved-from call accepted");
    // The call retains the adapter, owned pool and copied metadata.
#ifdef ARMKIT_TEST_COLLECTIVE
    const auto width=std::max(1u,contract.workers);
    for (uint32_t phase=0;phase<call.phases();++phase) {
        aks_pool_result result{8,9,10};
        check(call.run_worker(phase,0,width+1,result)==AKS_NATIVE_INVALID &&
              !result.completed && result.failed_task==UINT64_MAX && !result.task_status,
              "oversized team accepted or stale result returned");
    }
    int invalid=0;
    #pragma omp parallel num_threads(width) reduction(|:invalid)
    {
        try { op->check_worker(); } catch (...) { invalid=1; }
        aks_pool_result result{};
        invalid |= original.run_worker(0,omp_get_thread_num(),width,result)!=AKS_NATIVE_INVALID;
    }
    check(!invalid,"host worker setup or moved-from validation failed");
#endif
    op.reset(); owner.reset(); context.reset(); inputs.clear(); outputs.clear();
    for(auto& v:values) { v.shape.clear(); v.strides.clear(); }
    for(int round=0;round<2;++round) {
        for(size_t i=0;i<values.size();++i) values[i].load(root+"/input-"+std::to_string(round)+"-"+std::to_string(i)+".bin");
#ifdef ARMKIT_TEST_COLLECTIVE
        const auto threads=round ? width : 1;
#ifdef ARMKIT_TEST_RANGES
        // Each host iteration owns its slot. No worker waits for its peers.
        for (uint32_t phase=0;phase<call.phases();++phase) {
            const auto extent=call.extent(phase);
            aks_pool_result empty{};
            check(call.run_range(phase,0,extent.count,extent.count,empty)==AKS_NATIVE_OK &&
                  !empty.completed,"legal empty range rejected");
            check(call.run_range(phase,0,extent.count,extent.count+1,empty)==AKS_NATIVE_INVALID,
                  "out of bounds range accepted");
            if (!extent.count) continue;
            int failed=0;
            const uint32_t slots=std::min(threads,extent.slots);
            #pragma omp parallel for num_threads(threads) schedule(static) reduction(|:failed)
            for (uint32_t slot=0;slot<slots;++slot) {
                const auto index=slots-1-slot;
                const auto first=extent.count*index/slots;
                const auto last=extent.count*(index+1)/slots;
                const auto middle=first+(last-first)/2;
                aks_pool_result result{};
                failed|=call.run_range(phase,slot,middle,last,result);
                failed|=call.run_range(phase,slot,first,middle,result);
            }
            check(!failed,"bound range execution failed");
        }
#else
        call.run_parallel(threads);
#endif
#else
        call();
#endif
        for(size_t i=0;i<values.size();++i) values[i].compare(root+"/expected-"+std::to_string(round)+"-"+std::to_string(i)+".bin");
        for(size_t i=0;i<64;++i) check(workspace[i]==173 && workspace[workspace.size()-1-i]==173,"workspace guard");
    }
    call.release(); call.release();
    bool released_rejected=false;
    try { call(); } catch(const std::logic_error&) { released_rejected=true; }
    check(released_rejected,"released call accepted");
    std::cout<<"CPP_SOURCE_GRID_PASS\n";
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; } }
