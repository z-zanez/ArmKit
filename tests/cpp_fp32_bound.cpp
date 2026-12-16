#include <armkit/runtime.hpp>
#include <linux/prctl.h>
#include <sys/prctl.h>
#include <cstdio>

int main(int argc, char** argv) {
    try {
        if (argc != 5 || prctl(PR_SVE_SET_VL,64,0,0,0)<0) return 2;
        armkit::Operator op(argv[1]);
        const int m=std::stoi(argv[2]), n=std::stoi(argv[3]), k=std::stoi(argv[4]);
        std::vector<float> a(m*k), b(k*n), out(m*n+32,-13579.f);
        for (int i=0;i<m*k;++i) a[i]=float(i%5-2);
        for (int i=0;i<k*n;++i) b[i]=float(i%7-3);
        for (bool reverse: {false,true}) {
            const std::vector<int64_t> strides{k,reverse ? -1 : 1};
            const uint64_t offset=reverse ? (k-1)*4 : 0;
            auto call=op.prepare({op.tensor(false,0,a.data(),a.size()*4,false,offset,strides),
                                  op.input(1,b.data(),b.size()*4)},
                                 {op.output(0,out.data()+16,m*n*4)});
            for (int repeat=0;repeat<3;++repeat) {
                a[0]+=1.f;
                call();
                for (int i=0;i<m;++i) for (int j=0;j<n;++j) {
                    float expected=0;
                    for (int q=0;q<k;++q) expected+=a[i*k+(reverse ? k-1-q:q)]*b[q*n+j];
                    if (out[16+i*n+j]!=expected) throw std::runtime_error("matrix result mismatch");
                }
                for (int q=0;q<16;++q)
                    if (out[q]!=-13579.f || out[16+m*n+q]!=-13579.f)
                        throw std::runtime_error("output guard changed");
            }
        }
        std::puts("CPP_FP32_BOUND_PASS");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr,"%s\n",error.what());
        return 1;
    }
}
