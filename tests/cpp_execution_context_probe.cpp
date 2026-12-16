#include "runtime.hpp"
#include <dirent.h>
#include <iostream>

static void check(bool ok,const char *message) { if(!ok) throw std::runtime_error(message); }
static int threads() {
    auto *dir=opendir("/proc/self/task"); check(dir,"task directory");
    int n=0; while(auto *e=readdir(dir)) if(e->d_name[0]!='.') ++n;
    closedir(dir); return n;
}
struct Value {
    std::vector<float> storage;
    size_t count=0;
    armkit::TensorView bind(const armkit::Operator& op,bool output,unsigned index) {
        // tensor() owns the shape: keep its wrapper alive while reading it.
        auto metadata=op.tensor(output,index,nullptr,0,output); auto info=metadata.descriptor();
        count=1; for(unsigned j=0;j<info.rank;++j) count*=info.shape[j];
        storage.assign(count+32,-197);
        return op.tensor(output,index,storage.data()+16,count*sizeof(float),output);
    }
    void fill(float value) { for(size_t i=0;i<count;++i) storage[i+16]=value; }
    void guard() const {
        for(size_t i=0;i<16;++i) check(storage[i]==-197 && storage[count+16+i]==-197,"allocation guard");
    }
};
static void merge_checks(aks_execution_requirements base) {
    auto unchanged=base; auto next=base;
    for(unsigned fault=0;fault<7;++fault) {
        next=unchanged;
        if(fault==0) ++next.abi;
        if(fault==1) --next.size;
        if(fault==2) ++next.machine;
        if(fault==3) next.runtime_sha256[0]='x';
        if(fault==4) next.header_sha256[0]='x';
        if(fault==5) next.sve_bytes=base.sve_bytes==16?32:16;
        if(fault==6) next.sme_bytes=base.sme_bytes==16?32:16;
        bool rejected=false;
        try { armkit::detail::merge_requirements(base,next); } catch(const std::invalid_argument&) { rejected=true; }
        check(rejected && !std::memcmp(&base,&unchanged,sizeof(base)),"failed union changed state");
    }
}
int main(int argc,char **argv) { try {
    check(argc==9,"four exports and four CPUs required");
    std::vector<std::string> roots{argv[1],argv[2],argv[3],argv[4]};
    std::vector<int32_t> cpus; for(int i=5;i<argc;++i) cpus.push_back(std::stoi(argv[i]));
    for(bool reverse:{false,true}) {
        if(reverse) std::reverse(roots.begin(),roots.end());
        const auto initial=threads();
        auto context=std::make_unique<armkit::ExecutionContext>(roots,cpus);
        check(context->size()==4 && context->workers()==4 && threads()==initial+4,"one shared worker budget");
        check(context->requirements().sve_bytes==64 && context->requirements().sme_bytes==64,"union of vector states");
        merge_checks(context->requirements());
        std::vector<std::vector<Value>> values(4);
        std::vector<armkit::PreparedCall> calls; std::vector<unsigned> input_counts;
        for(size_t i=0;i<4;++i) {
            const auto& op=context->at(i); const auto& contract=op.contract();
            check(contract.outputs==1,"one fixture output");
            values[i].resize(contract.inputs+1); input_counts.push_back(contract.inputs);
            std::vector<armkit::TensorView> inputs,outputs;
            for(unsigned j=0;j<contract.inputs;++j) inputs.push_back(values[i][j].bind(op,false,j));
            outputs.push_back(values[i].back().bind(op,true,0));
            calls.push_back(op.prepare(inputs,outputs));
        }
        context.reset();
        for(int round=0;round<3;++round) {
            for(size_t i=0;i<calls.size();++i) {
                for(unsigned j=0;j<input_counts[i];++j) values[i][j].fill(float(1+round+j));
                values[i].back().fill(-999); calls[i]();
                const float expected=input_counts[i]==1?2*(1+round)+1:33*(1+round)*(2+round)+1;
                const auto& out=values[i].back();
                for(size_t j=0;j<out.count;++j) check(out.storage[j+16]==expected,"fresh-input result");
                for(const auto& value:values[i]) value.guard();
            }
        }
    }
    {
        const auto before=threads(); armkit::ExecutionContext serial({argv[3],argv[4]});
        check(serial.workers()==0 && threads()==before,"serial context creates workers");
    }
    bool rejected=false;
    try { armkit::ExecutionContext empty(std::vector<std::string>{}); }
    catch(const std::invalid_argument&) { rejected=true; }
    check(rejected,"empty collection accepted");
    std::cout<<"CPP_EXECUTION_CONTEXT_PASS\n";
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; } }
