#include "runtime.hpp"
#include <dirent.h>
#include <iostream>

static void check(bool ok,const char *message) {
    if (!ok) throw std::runtime_error(message);
}
static int threads() {
    auto *dir=opendir("/proc/self/task"); check(dir,"task directory");
    int count=0; while(auto *entry=readdir(dir)) if(entry->d_name[0]!='.') ++count;
    closedir(dir); return count;
}
int main(int argc,char **argv) { try {
    check(argc==7,"provider borrower four CPUs required");
    std::vector<int32_t> cpus;
    for(int i=3;i<argc;++i) cpus.push_back(std::stoi(argv[i]));
    const auto initial=threads();
    auto owner=std::make_unique<armkit::Operator>(argv[1],cpus);
    check(threads()==initial+4,"provider worker count");
    auto borrower=std::make_unique<armkit::Operator>(armkit::Operator::sharing(argv[2],*owner));
    check(threads()==initial+4,"new workers on attachment");
    bool rejected=false;
    try { auto invalid=armkit::Operator::sharing(argv[2],*borrower); }
    catch(const armkit::Error& e) { rejected=e.status==AKS_NATIVE_INVALID; }
    check(rejected,"borrower lends onward");
    constexpr size_t n=4097;
    std::vector<float> x(n+32,-197),y(n+32,-197);
    auto input=borrower->input(0,x.data()+16,n*sizeof(float));
    auto output=borrower->output(0,y.data()+16,n*sizeof(float));
    auto prepared=borrower->prepare({input},{output});
    owner.reset(); borrower.reset();
    for(int repeat=0;repeat<3;++repeat) {
        for(size_t i=0;i<n;++i) { x[i+16]=static_cast<float>(i%31)*.125f-repeat; y[i+16]=-999; }
        prepared();
        for(size_t i=0;i<n;++i) check(y[i+16]==x[i+16]*2+1,"changed-input result");
        for(size_t i=0;i<16;++i) check(x[i]==-197 && y[i]==-197 && x[n+16+i]==-197 && y[n+16+i]==-197,"guard");
    }
    prepared.release();
    std::cout<<"CPP_EXECUTOR_PASS\n";
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; } }
