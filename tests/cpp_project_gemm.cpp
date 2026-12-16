#include <gemm.hpp>
#include <cmath>
#include <iostream>
#include <vector>
int main(int argc,char** argv) {
    try {
        armkit::Operator op(argc>1?argv[1]:armkit::generated::gemm_bundle);
        constexpr int m=33,k=17,n=29;
        std::vector<float> a(m*k),b(k*n),c(m*n+2,-999.f);
        std::vector<armkit::TensorView> inputs;
        for (size_t i=0;i<armkit::generated::gemm_inputs.size();++i) {
            const std::string name=armkit::generated::gemm_inputs[i];
            auto& v=name=="a"?a:b;
            if (name!="a" && name!="b") throw std::runtime_error("unknown input name");
            inputs.push_back(op.input(i,v.data(),v.size()*sizeof(float)));
        }
        std::vector<std::max_align_t> scratch((op.contract().workspace_bytes+sizeof(std::max_align_t)-1)/sizeof(std::max_align_t));
        auto call=op.prepare(inputs,{op.output(0,c.data(),m*n*sizeof(float))},
                             scratch.data(),op.contract().workspace_bytes);
        for(int replay=0;replay<3;++replay) {
            for(size_t i=0;i<a.size();++i) a[i]=float(int(i%7)-3+replay);
            for(size_t i=0;i<b.size();++i) b[i]=float(int(i%5)-2);
            call();
            for(int i=0;i<m;++i) for(int j=0;j<n;++j) {
                float expected=0; for(int t=0;t<k;++t) expected+=a[i*k+t]*b[t*n+j];
                if(c[i*n+j]!=expected) throw std::runtime_error("GEMM mismatch");
            }
            if(c[m*n]!=-999 || c[m*n+1]!=-999) throw std::runtime_error("guard overwritten");
        }
        std::cout<<"ARMKIT_CPP_GEMM_PASS\n";
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
