// Deterministic shared-gate and cancellation checks: no timing-race assertions.
#include "grid_deployment.h"
#include "graph_sequence.h"
#include <condition_variable>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>
#include <sys/wait.h>
#include <sched.h>
#include <unistd.h>

static void check(bool ok,const std::string& message) { if(!ok) throw std::runtime_error(message); }
template<class T> static T symbol(void *lib,const char *name) {
    auto fn=reinterpret_cast<T>(dlsym(lib,name)); check(fn,name); return fn;
}
static int threads() {
    auto *dir=opendir("/proc/self/task"); check(dir,"task directory");
    int count=0; while(auto *entry=readdir(dir)) if(entry->d_name[0]!='.') ++count;
    closedir(dir); return count;
}
struct Provider {
    bool grid;
    void *library;
    aks_native_operator *op=nullptr;
    aks_source_grid *g=nullptr;
    Provider(const std::string& path,const std::vector<int32_t>& cpus) {
        grid=bool(std::ifstream(path+"/native-grid.json"));
        library=dlopen((path+(grid?"/runtime/grid.so":"/runtime/operator.so")).c_str(),RTLD_NOW|RTLD_LOCAL);
        check(library,"provider library"); char error[512]{};
        int status=grid?symbol<decltype(&aks_source_grid_open)>(library,"aks_source_grid_open")(
            path.c_str(),cpus.data(),cpus.size(),&g,error,sizeof(error)):
            symbol<decltype(&aks_native_open)>(library,"aks_native_open")(
            path.c_str(),cpus.data(),cpus.size(),&op,error,sizeof(error));
        check(!status,error);
    }
    int executor(uint32_t workers,aks_native_executor_interface *out) {
        char error[512]{};
        return grid?symbol<decltype(&aks_source_grid_get_executor)>(library,"aks_source_grid_get_executor")(
            g,workers,out,error,sizeof(error)):symbol<decltype(&aks_native_get_executor)>(library,"aks_native_get_executor")(
            op,workers,out,error,sizeof(error));
    }
    int cancel() {
        return grid?symbol<decltype(&aks_source_grid_cancel)>(library,"aks_source_grid_cancel")(g):
            symbol<decltype(&aks_native_cancel)>(library,"aks_native_cancel")(op);
    }
    int close() {
        return grid?symbol<decltype(&aks_source_grid_close)>(library,"aks_source_grid_close")(g):
            symbol<decltype(&aks_native_close)>(library,"aks_native_close")(op);
    }
};
struct Block {
    std::mutex mutex;
    std::condition_variable ready;
    bool entered=false,proceed=false;
    int completed=0,cpu=-1;
};
static int block(void **inputs,void **,const int64_t *,void *) {
    auto& s=*static_cast<Block*>(inputs[0]);
    std::unique_lock<std::mutex> lock(s.mutex);
    s.cpu=sched_getcpu(); s.entered=true; s.ready.notify_one();
    s.ready.wait(lock,[&]{return s.proceed;}); return 0;
}
static int after(void **inputs,void **,const int64_t *,void *) {
    ++static_cast<Block*>(inputs[0])->completed; return 0;
}
int main(int argc,char **argv) { try {
    check(argc==7,"provider borrower four CPUs required");
    std::vector<int32_t> cpus;
    for(int i=3;i<argc;++i) cpus.push_back(std::stoi(argv[i]));
    int initial=threads(); Provider owner(argv[1],cpus);
    check(threads()==initial+4,"provider workers");
    void *lib=dlopen((std::string(argv[2])+"/runtime/grid.so").c_str(),RTLD_NOW|RTLD_LOCAL);
    check(lib,"borrower library");
    auto contract=symbol<decltype(&aks_source_grid_contract)>(lib,"aks_source_grid_contract");
    auto open=symbol<decltype(&aks_source_grid_open_shared)>(lib,"aks_source_grid_open_shared");
    auto close=symbol<decltype(&aks_source_grid_close)>(lib,"aks_source_grid_close");
    auto get=symbol<decltype(&aks_source_grid_get_executor)>(lib,"aks_source_grid_get_executor");
    auto cancel=symbol<decltype(&aks_source_grid_cancel)>(lib,"aks_source_grid_cancel");
    auto prepare=symbol<decltype(&aks_source_grid_prepare)>(lib,"aks_source_grid_prepare");
    auto replay=symbol<decltype(&aks_source_grid_replay)>(lib,"aks_source_grid_replay");
    auto release=symbol<decltype(&aks_source_grid_release)>(lib,"aks_source_grid_release");
    aks_operator_contract spec{}; check(!contract(&spec),"contract");
    aks_native_executor_interface lease{},other{},bad{};
    check(owner.executor(0,&bad)==AKS_NATIVE_INVALID && !bad.stages.context,"zero budget");
    check(owner.executor(5,&bad)==AKS_NATIVE_INVALID && !bad.stages.context,"excess budget");
    check(owner.executor(1,nullptr)==AKS_NATIVE_INVALID,"null descriptor");
    check(!owner.executor(spec.workers,&lease) && !owner.executor(spec.workers==4?2:4,&other),"leases");
    char error[512]{}; aks_source_grid *borrower=nullptr,*sibling=nullptr;
    for(int fault=0;fault<14;++fault) {
        bad=lease;
        switch(fault) {
            case 0: ++bad.abi; break;
            case 1: --bad.size; break;
            case 2: bad.runtime_library=nullptr; break;
            case 3: bad.run_sequence=nullptr; break;
            case 4: bad.runtime_sha256[0]=bad.runtime_sha256[0]=='0'?'1':'0'; break;
            case 5: bad.runtime_sha256[64]='x'; break;
            case 6: ++bad.stages.workers; break;
            case 7: ++bad.stages.abi; break;
            case 8: --bad.stages.size; break;
            case 9: bad.stages.context=nullptr; break;
            case 10: bad.stages.run=nullptr; break;
            case 11: bad.stages.retain=nullptr; break;
            case 12: bad.stages.header_sha256[0]='x'; break;
            case 13: bad.stages.sve_bytes=bad.stages.sve_bytes?0:16; break;
        }
        borrower=reinterpret_cast<aks_source_grid*>(1);
        int status=open(argv[2],&bad,&borrower,error,sizeof(error));
        check((status==AKS_NATIVE_INVALID || status==AKS_NATIVE_TARGET) && !borrower,"invalid lease accepted");
    }
    check(open(argv[2],nullptr,&borrower,error,sizeof(error))==AKS_NATIVE_INVALID && !borrower,"null lease");
    check(!open(argv[2],&lease,&borrower,error,sizeof(error)),error);
    check(!open(argv[2],&lease,&sibling,error,sizeof(error)),error);
    check(threads()==initial+4,"borrower adds workers");
    check(owner.close()==AKS_NATIVE_BUSY,"attached owner closed");
    check(get(borrower,1,&bad,error,sizeof(error))==AKS_NATIVE_INVALID && !bad.stages.context,"borrower lends onward");
    constexpr size_t n=4097;
    std::vector<float> x(n,2),y(n,-999);
    const int64_t input_shape[]={n},output_shape[]={1,n};
    aks_buffer in{x.data(),n*4,0,AKS_F32,1,input_shape,nullptr,0};
    aks_buffer out{y.data(),n*4,0,AKS_F32,2,output_shape,nullptr,1};
    std::vector<uint64_t> scratch((spec.workspace_bytes+7)/8);
    aks_source_grid_call *call=nullptr;
    check(!prepare(borrower,&in,1,&out,1,scratch.data(),spec.workspace_bytes,&call,error,sizeof(error)),error);
    check(close(borrower)==AKS_NATIVE_BUSY,"bound borrower closed");
    auto create=symbol<decltype(&aks_graph_create)>(lease.runtime_library,"aks_graph_create");
    auto destroy=symbol<decltype(&aks_graph_destroy)>(lease.runtime_library,"aks_graph_destroy");
    auto sequence=symbol<decltype(&aks_graph_sequence_create)>(lease.runtime_library,"aks_graph_sequence_create");
    auto free_sequence=symbol<decltype(&aks_graph_sequence_destroy)>(lease.runtime_library,"aks_graph_sequence_destroy");
    // Test graph -> stages and stages -> graph exclusion, both with and
    // without cancellation. A held task establishes that work is active.
    for(bool graph:{false,true}) for(bool stop:{false,true}) {
        Block state; void *inputs[]={&state};
        aks_task tasks[]={{block,inputs,nullptr,nullptr,nullptr},{after,inputs,nullptr,nullptr,nullptr}};
        aks_graph *graphs[2]{};
        for(int i=0;i<2;++i) { aks_graph_node node{tasks+i,1,nullptr,0}; check(!create(&node,1,graphs+i),"graph create"); }
        aks_graph_sequence *seq=nullptr; check(!sequence(graphs,2,&seq),"sequence create");
        aks_stage stages[]={{tasks,1,AKS_POOL_STATIC},{tasks+1,1,AKS_POOL_STATIC}};
        int status=-1; aks_pool_result result{};
        std::thread submit([&] {
            char detail[512]{};
            status=graph?lease.run_sequence(lease.stages.context,borrower,seq,&result,detail,sizeof(detail)):
                lease.stages.run(lease.stages.context,borrower,stages,2,&result,detail,sizeof(detail));
        });
        { std::unique_lock<std::mutex> lock(state.mutex); state.ready.wait(lock,[&]{return state.entered;}); }
        aks_pool_result counts{};
        int conflict=graph?other.stages.run(other.stages.context,sibling,nullptr,0,&counts,error,sizeof(error)):
            other.run_sequence(other.stages.context,sibling,seq,&counts,error,sizeof(error));
        bool checks=conflict==AKS_NATIVE_BUSY && cancel(sibling)==0 && owner.cancel()==0;
        checks=checks && replay(call,&counts,error,sizeof(error))==AKS_NATIVE_BUSY && counts.completed==0;
        if(stop) checks=checks && cancel(borrower)==1;
        { std::lock_guard<std::mutex> lock(state.mutex); state.proceed=true; state.ready.notify_one(); }
        submit.join();
        check(checks,"exclusion/cancel isolation");
        check(status==(stop?AKS_NATIVE_EXECUTION:AKS_NATIVE_OK),"submission status");
        check(result.completed==uint64_t(stop?1:2) && state.completed==(stop?0:1),"sequence barrier/cancel");
        bool placed=false; for(unsigned i=0;i<lease.stages.workers;++i) placed|=state.cpu==cpus[i];
        check(placed,"worker budget placement");
        check(!free_sequence(seq) && !destroy(graphs[0]) && !destroy(graphs[1]),"graph release");
        check(!replay(call,&counts,error,sizeof(error)),error);
        for(auto value:y) check(value==5,"reuse after cancellation");
    }
    pid_t child=fork(); check(child>=0,"fork");
    if(!child) {
        aks_pool_result counts{};
        bool valid=owner.executor(2,&bad)==AKS_NATIVE_FORKED && owner.cancel()==-AKS_NATIVE_FORKED &&
            get(borrower,1,&bad,error,sizeof(error))==AKS_NATIVE_FORKED &&
            replay(call,&counts,error,sizeof(error))==AKS_NATIVE_FORKED &&
            close(borrower)==AKS_NATIVE_FORKED && cancel(borrower)==-AKS_NATIVE_FORKED;
        _exit(valid?0:1);
    }
    int status; check(waitpid(child,&status,0)==child && WIFEXITED(status) && !WEXITSTATUS(status),"fork rejection");
    check(!release(call) && !close(borrower),"release borrower");
    check(owner.close()==AKS_NATIVE_BUSY,"sibling retention");
    check(!close(sibling) && !owner.close(),"release provider");
    dlclose(lib); dlclose(owner.library);
    std::cout<<"NATIVE_EXECUTOR_PASS\n";
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; } }
