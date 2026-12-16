#include "runtime.hpp"
#include <dirent.h>
#include <iostream>
#include <sys/auxv.h>
#include <sys/prctl.h>

static void check(bool ok,const char *message) { if(!ok) throw std::runtime_error(message); }
template<class T> static T symbol(void *lib,const char *name) {
    auto fn=reinterpret_cast<T>(dlsym(lib,name)); check(fn,name); return fn;
}
static int threads() {
    auto *dir=opendir("/proc/self/task"); check(dir,"task directory");
    int n=0; while(auto *e=readdir(dir)) if(e->d_name[0]!='.') ++n;
    closedir(dir); return n;
}
struct Plan {
    void *library;
    bool grid;
    aks_native_operator *op=nullptr;
    aks_source_grid *g=nullptr;
    std::string root;
    explicit Plan(const char *path):root(path) {
        grid=bool(std::ifstream(root+"/native-grid.json"));
        library=dlopen((root+(grid?"/runtime/grid.so":"/runtime/operator.so")).c_str(),RTLD_NOW|RTLD_LOCAL);
        check(library,"adapter load");
    }
    aks_execution_requirements requirements() const {
        aks_execution_requirements out{};
        auto get=symbol<int(*)(aks_execution_requirements*)>(library,
            grid?"aks_source_grid_requirements":"aks_native_requirements");
        check(get(nullptr)==AKS_NATIVE_INVALID,"null requirements output");
        check(!get(&out),"requirements query"); return out;
    }
    int open(const std::vector<int32_t>& cpus,const aks_execution_requirements *r,char *error) {
        return grid?symbol<decltype(&aks_source_grid_open_configured)>(library,"aks_source_grid_open_configured")(
            root.c_str(),cpus.data(),cpus.size(),r,&g,error,512):
            symbol<decltype(&aks_native_open_configured)>(library,"aks_native_open_configured")(
            root.c_str(),cpus.data(),cpus.size(),r,&op,error,512);
    }
    aks_native_executor_interface lease(unsigned workers) const {
        aks_native_executor_interface out{}; char error[512]{};
        int status=grid?symbol<decltype(&aks_source_grid_get_executor)>(library,"aks_source_grid_get_executor")(
            g,workers,&out,error,sizeof(error)):symbol<decltype(&aks_native_get_executor)>(library,"aks_native_get_executor")(
            op,workers,&out,error,sizeof(error));
        check(!status,error); return out;
    }
    void close() {
        int status=grid?symbol<decltype(&aks_source_grid_close)>(library,"aks_source_grid_close")(g):
            symbol<decltype(&aks_native_close)>(library,"aks_native_close")(op);
        check(!status,"owner close"); g=nullptr; op=nullptr;
    }
    ~Plan() {
        if(op || g) { try { close(); } catch(...) { return; } }
        if(library) dlclose(library);
    }
};
struct Observed { int cpu,sve,sme; };
static int inspect_worker(void **,void **outputs,const int64_t *,void *) {
    auto *o=static_cast<Observed*>(outputs[0]);
    *o={sched_getcpu(),prctl(51,0UL,0UL,0UL,0UL)&65535,prctl(64,0UL,0UL,0UL,0UL)&65535};
    return 0;
}
int main(int argc,char **argv) { try {
    check(argc==7,"two exports and four CPUs required");
    std::vector<int32_t> cpus; for(int i=3;i<argc;++i) cpus.push_back(std::stoi(argv[i]));
    const int initial=threads(); Plan owner(argv[1]),other(argv[2]);
    const auto minimum=owner.requirements(); auto combined=minimum;
    armkit::detail::merge_requirements(combined,other.requirements());
    check(combined.sve_bytes && combined.sme_bytes,"complementary states");
    char error[512]{};
    for(unsigned fault=0;fault<13;++fault) {
        auto invalid=combined;
        if(fault==0) ++invalid.abi;
        if(fault==1) --invalid.size;
        if(fault==2) ++invalid.workers;
        if(fault==3) ++invalid.machine;
        if(fault==4) invalid.runtime_sha256[0]='x';
        if(fault==5) invalid.header_sha256[0]='x';
        if(fault==6) invalid.runtime_sha256[64]='x';
        if(fault==7) invalid.hwcap=invalid.hwcap2=0;
        if(fault==8) { if(minimum.sve_bytes) invalid.sve_bytes=0; else invalid.sme_bytes=0; }
        if(fault==9) invalid.sve_bytes=7;
        if(fault==10) {
            uint64_t unavailable=~uint64_t(getauxval(26));
            check(unavailable,"no unavailable capability for fixture");
            invalid.hwcap2|=unavailable&(~unavailable+1);
        }
        if(fault==11) invalid.hwcap2&=~(uint64_t(1)<<23);
        if(fault==12) invalid.header_sha256[64]='x';
        int status=owner.open(cpus,&invalid,error);
        check((status==AKS_NATIVE_INVALID || status==AKS_NATIVE_TARGET) && !owner.op && !owner.g,"invalid state accepted");
        check(threads()==initial,"invalid state created workers");
    }
    check(owner.open(cpus,nullptr,error)==AKS_NATIVE_INVALID && !owner.op && !owner.g,"null state accepted");
    auto fewer=cpus; fewer.pop_back();
    check(owner.open(fewer,&combined,error)==AKS_NATIVE_INVALID && !owner.op && !owner.g,"CPU budget accepted");
    check(!owner.open(cpus,&combined,error),error);
    check(threads()==initial+4,"configured worker budget");
    auto current=owner.requirements();
    check(minimum.sve_bytes==current.sve_bytes && minimum.sme_bytes==current.sme_bytes &&
          minimum.workers==current.workers && minimum.hwcap==current.hwcap && minimum.hwcap2==current.hwcap2 &&
          !std::strcmp(minimum.runtime_sha256,current.runtime_sha256),"compiled requirements mutated");
    for(unsigned budget:{2u,4u}) {
        auto lease=owner.lease(budget);
        check(lease.stages.sve_bytes==combined.sve_bytes && lease.stages.sme_bytes==combined.sme_bytes,"lease reports minimum rather than established state");
        Observed observed[4]{}; void *outputs[4]; aks_task tasks[4];
        for(unsigned i=0;i<4;++i) { outputs[i]=observed+i; tasks[i]={inspect_worker,nullptr,outputs+i,nullptr,nullptr}; }
        aks_stage stage{tasks,4,AKS_POOL_STATIC}; aks_pool_result result{};
        check(!lease.stages.run(lease.stages.context,&lease,&stage,1,&result,error,sizeof(error)),error);
        check(result.completed==4,"worker inspection incomplete");
        for(const auto& o:observed) {
            check(o.sve==int(combined.sve_bytes) && o.sme==int(combined.sme_bytes),"worker vector state differs");
            bool permitted=false; for(unsigned i=0;i<budget;++i) permitted|=o.cpu==cpus[i];
            check(permitted,"worker outside budget");
        }
        check(threads()==initial+4,"worker view creates threads");
    }
    owner.close(); std::cout<<"NATIVE_EXECUTION_STATE_PASS\n";
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; } }
