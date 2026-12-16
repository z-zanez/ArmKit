#include <armkit/runtime.hpp>
#include <cstdint>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc!=2) throw std::runtime_error("bundle required");
        constexpr size_t m=37, n=81, k=101;
        armkit::Operator op(argv[1]);
        std::vector<int8_t> a(m*k), b(k*n);
        std::vector<int32_t> out(m*n+2,-1234567);
        auto call=op.prepare({op.input(0,a.data(),a.size()),op.input(1,b.data(),b.size())},
            {op.output(0,out.data(),m*n*sizeof(int32_t))});
        for (int repeat=0;repeat<3;++repeat) {
            for (size_t i=0;i<a.size();++i) a[i]=int8_t(int(i%15)-7+repeat);
            for (size_t i=0;i<b.size();++i) b[i]=int8_t(int(i%11)-5-repeat);
            call();
            for (size_t i=0;i<m;++i) for (size_t j=0;j<n;++j) {
                int32_t expected=0;
                for (size_t q=0;q<k;++q) expected+=int32_t(a[i*k+q])*int32_t(b[q*n+j]);
                if (out[i*n+j]!=expected) throw std::runtime_error("incorrect INT8 product");
            }
            if (out[m*n]!=-1234567 || out[m*n+1]!=-1234567)
                throw std::runtime_error("output guard changed");
        }
        std::cout<<"CPP_INT8_PACK_ENTRY_PASS\n";
    } catch (const std::exception& error) {
        std::cerr<<error.what()<<'\n'; return 1;
    }
}
