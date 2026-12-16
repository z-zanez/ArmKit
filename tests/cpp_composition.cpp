#include <armkit/runtime.hpp>
#include <cmath>
#include <iostream>
#include <vector>

int main(int argc,char** argv) {
    try {
        if(argc!=6) throw std::runtime_error("bundle and four input names required");
        constexpr int m=65,k=19,h=35,n=17;
        armkit::ExecutionContext context({argv[1],argv[1]});
        const auto &op=context.at(0);
        std::vector<float> x(m*k*2),a(k*h),b(h*n),bias(h),out(m*n+16,-777.f),other(m*n);
        std::vector<armkit::TensorView> inputs;
        for(int i=0;i<4;++i) {
            std::string name=argv[i+2];
            if(name=="x") inputs.push_back(op.tensor(false,i,x.data(),x.size()*sizeof(float),false,
                2*(k-1)*sizeof(float),{2*k,-2}));
            else if(name=="a") inputs.push_back(op.input(i,a.data(),a.size()*sizeof(float)));
            else if(name=="b") inputs.push_back(op.input(i,b.data(),b.size()*sizeof(float)));
            else if(name=="bias") inputs.push_back(op.input(i,bias.data(),bias.size()*sizeof(float)));
            else throw std::runtime_error("unknown input name");
        }
        auto output=op.output(0,out.data(),m*n*sizeof(float));
        auto duplicate=op.output(1,out.data(),m*n*sizeof(float));
        const auto bytes=op.contract().workspace_bytes;
        std::vector<uint64_t> scratch((bytes+7)/8+8,0xd5d5d5d5d5d5d5d5ULL);
        auto call=op.prepare(inputs,{output,duplicate},scratch.data(),bytes);
        auto borrowed=context.at(1).prepare(inputs,{output,duplicate});
        bool rejected=false;
        try { auto bad=op.prepare(inputs,{output,op.output(1,other.data(),other.size()*sizeof(float))}); }
        catch(const armkit::Error&) { rejected=true; }
        if(!rejected) throw std::runtime_error("distinct repeated outputs accepted");
        for(int replay=0;replay<3;++replay) {
            for(size_t i=0;i<x.size();++i)x[i]=float(int(i%7)-3+replay);
            for(size_t i=0;i<a.size();++i)a[i]=float(int(i%5)-2);
            for(size_t i=0;i<b.size();++i)b[i]=float(int(i%3)-1);
            for(size_t i=0;i<bias.size();++i)bias[i]=float(int(i%3))*.5f;
            std::vector<float> hidden(m*h);
            for(int i=0;i<m;++i)for(int j=0;j<h;++j) {
                float sum=0;
                for(int q=0;q<k;++q)sum+=(x[2*(i*k+k-1-q)]+1)*a[q*h+j];
                hidden[i*h+j]=std::max(sum+bias[j],0.f);
            }
            for(auto *run:{&call,&borrowed}) {
                (*run)();
                for(int i=0;i<m;++i)for(int j=0;j<n;++j) {
                    float sum=0;for(int q=0;q<h;++q)sum+=hidden[i*h+q]*b[q*n+j];
                    if(out[i*n+j]!=sum)throw std::runtime_error("composition result differs");
                }
                for(size_t i=m*n;i<out.size();++i)if(out[i]!=-777.f)throw std::runtime_error("output guard changed");
                for(size_t i=(bytes+7)/8;i<scratch.size();++i)
                    if(scratch[i]!=0xd5d5d5d5d5d5d5d5ULL)throw std::runtime_error("workspace guard changed");
            }
        }
        std::cout<<"CPP_COMPOSITION_PASS\n";
        return 0;
    } catch(const std::exception &error) {std::cerr<<error.what()<<'\n';return 1;}
}
