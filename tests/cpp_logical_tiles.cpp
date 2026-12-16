#include <armkit/runtime.hpp>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc!=3) throw std::runtime_error("bundle and expected width required");
        const auto width=std::stoul(argv[2]);
        armkit::Operator op(argv[1]);
        std::vector<float> x(4096), output(width+2,-123.0f);
        auto call=op.prepare({op.input(0,x.data(),x.size()*sizeof(float))},
                             {op.output(0,output.data(),width*sizeof(float))});
        for (size_t step=0;step<3;++step) {
            for (size_t i=0;i<x.size();++i) x[i]=float(i+step);
            call();
            for (size_t i=0;i<width;++i)
                if (output[i]!=2*x[i]+1) throw std::runtime_error("incorrect tile output");
            if (output[width]!=-123.0f || output[width+1]!=-123.0f)
                throw std::runtime_error("output guard changed");
        }
        std::cout<<"CPP_LOGICAL_TILE_PASS "<<width<<"\n";
    } catch (const std::exception& error) {
        std::cerr<<error.what()<<'\n'; return 1;
    }
}
