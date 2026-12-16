#include "grid_deployment.h"
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstring>
#include <sys/wait.h>
#include <unistd.h>
static void check(bool value,const std::string &why) { if (!value) throw std::runtime_error(why); }
template<class T> static T symbol(void *lib,const char *name) {
    auto p=reinterpret_cast<T>(dlsym(lib,name)); check(p,name); return p;
}
struct Value {
    std::vector<unsigned char> bytes;
    std::vector<int64_t> shape,strides;
    aks_buffer buffer{};
    void load(const std::string &path) {
        std::ifstream f(path,std::ios::binary); check(bool(f),path);
        f.read(reinterpret_cast<char*>(buffer.storage),buffer.storage_bytes);
        check(static_cast<uint64_t>(f.gcount())==buffer.storage_bytes,"input size");
    }
    void compare(const std::string &path) {
        std::ifstream f(path,std::ios::binary); check(bool(f),path);
        std::vector<unsigned char> expected(buffer.storage_bytes);
        f.read(reinterpret_cast<char*>(expected.data()),expected.size());
        check(static_cast<size_t>(f.gcount())==expected.size(),"expected size");
        check(!expected.size() || !std::memcmp(expected.data(),buffer.storage,expected.size()),path+" values");
        for (size_t i=0;i<64;++i) check(bytes[i]==173 && bytes[bytes.size()-1-i]==173,"tensor guard");
    }
};
int main(int argc,char **argv) { try {
    check(argc>=4,"bundle fixture cpus");
    std::string bundle=argv[1], root=argv[2];
    std::vector<int32_t> cpus; for(int i=3;i<argc;++i) if(std::string(argv[i])!="empty") cpus.push_back(std::stoi(argv[i]));
    void *lib=dlopen((bundle+"/runtime/grid.so").c_str(),RTLD_NOW|RTLD_LOCAL);
    if(!lib) throw std::runtime_error(dlerror());
    auto contract=symbol<decltype(&aks_source_grid_contract)>(lib,"aks_source_grid_contract");
    auto open=symbol<decltype(&aks_source_grid_open)>(lib,"aks_source_grid_open");
    auto prepare=symbol<decltype(&aks_source_grid_prepare)>(lib,"aks_source_grid_prepare");
    auto replay=symbol<decltype(&aks_source_grid_replay)>(lib,"aks_source_grid_replay");
    auto release=symbol<decltype(&aks_source_grid_release)>(lib,"aks_source_grid_release");
    auto close=symbol<decltype(&aks_source_grid_close)>(lib,"aks_source_grid_close");
    auto cancel=symbol<decltype(&aks_source_grid_cancel)>(lib,"aks_source_grid_cancel");
    aks_operator_contract c{}; check(!contract(&c),"contract");
    char error[1024]={}; aks_source_grid *grid=nullptr;
    int status=open(bundle.c_str(),cpus.data(),cpus.size(),&grid,error,sizeof(error));
    check(!status,error);
    check(cancel(grid)==0,"idle cancel");
    std::ifstream description(root+"/io.txt");
    std::vector<Value> values(c.inputs+c.outputs);
    std::vector<aks_buffer> inputs,outputs;
    for(size_t i=0;i<values.size();++i) {
        auto &v=values[i]; uint64_t size,offset; uint32_t dtype,rank;
        description>>dtype>>rank>>size>>offset;
        v.shape.resize(rank); v.strides.resize(rank);
        for(auto &x:v.shape) description>>x;
        for(auto &x:v.strides) description>>x;
        check(bool(description),"buffer metadata");
        v.bytes.assign(size+128,173);
        v.buffer={v.bytes.data()+64,size,offset,dtype,rank,v.shape.data(),v.strides.data(),1};
        (i<c.inputs?inputs:outputs).push_back(v.buffer);
    }
    std::vector<unsigned char> scratch(c.workspace_bytes+128,173);
    aks_source_grid_call *call=nullptr;
    unsigned alignment=0;
    std::ifstream(root+"/alignment.txt") >> alignment;
    check(alignment==4 || alignment==8,"missing workspace alignment fixture");
    unsigned char *offset=scratch.data()+((4-reinterpret_cast<uintptr_t>(scratch.data()))&7);
    status=prepare(grid,inputs.data(),inputs.size(),outputs.data(),outputs.size(),offset,
                   c.workspace_bytes,&call,error,sizeof(error));
    if (alignment==8) check(status==AKS_NATIVE_INVALID && !call,"misaligned workspace accepted");
    else { check(!status,error); check(!release(call),"release offset workspace"); call=nullptr; }
    if(c.workspace_bytes) {
        check(prepare(grid,inputs.data(),inputs.size(),outputs.data(),outputs.size(),scratch.data()+64,
            c.workspace_bytes-1,&call,error,sizeof(error))==AKS_NATIVE_INVALID && !call,"undersized workspace accepted");
    }
    if(!outputs.empty()) {
        outputs[0].writable=0;
        check(prepare(grid,inputs.data(),inputs.size(),outputs.data(),outputs.size(),scratch.data()+64,
            c.workspace_bytes,&call,error,sizeof(error))==AKS_NATIVE_INVALID && !call,"readonly output accepted");
        outputs[0].writable=1;
    }
    if(!inputs.empty()) {
        auto dtype=inputs[0].dtype; inputs[0].dtype=0;
        check(prepare(grid,inputs.data(),inputs.size(),outputs.data(),outputs.size(),scratch.data()+64,
            c.workspace_bytes,&call,error,sizeof(error))==AKS_NATIVE_INVALID && !call,"invalid dtype accepted");
        inputs[0].dtype=dtype;
    }
    status=prepare(grid,inputs.data(),inputs.size(),outputs.data(),outputs.size(),scratch.data()+64,
        c.workspace_bytes,&call,error,sizeof(error));
    check(!status,error);
    check(close(grid)==AKS_NATIVE_BUSY,"close with live call");
    // prepare must copy metadata, not retain caller descriptors.
    for(auto &v:values) { std::fill(v.shape.begin(),v.shape.end(),-7); std::fill(v.strides.begin(),v.strides.end(),-9); }
    inputs.clear(); outputs.clear();
    for(int round=0;round<2;++round) {
        for(size_t i=0;i<values.size();++i) values[i].load(root+"/input-"+std::to_string(round)+"-"+std::to_string(i)+".bin");
        aks_pool_result result{};
        status=replay(call,&result,error,sizeof(error)); check(!status,error);
        for(size_t i=0;i<values.size();++i) values[i].compare(root+"/expected-"+std::to_string(round)+"-"+std::to_string(i)+".bin");
        for(size_t i=0;i<64;++i) check(scratch[i]==173 && scratch[scratch.size()-1-i]==173,"workspace guard");
    }
    pid_t child=fork(); check(child>=0,"fork");
    if(!child) { aks_pool_result r{}; _exit(replay(call,&r,error,sizeof(error))==AKS_NATIVE_FORKED && close(grid)==AKS_NATIVE_FORKED ? 0 : 1); }
    int exit_status=0; check(waitpid(child,&exit_status,0)==child && WIFEXITED(exit_status) && WEXITSTATUS(exit_status)==0,"forked handle accepted");
    check(!release(call),"release"); check(!close(grid),"close"); dlclose(lib);
    std::cout<<"CPP_SOURCE_GRID_PASS\n"; return 0;
} catch(const std::exception &e) { std::cerr<<e.what()<<'\n'; return 1; } }
