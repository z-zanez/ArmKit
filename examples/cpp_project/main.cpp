#include <affine.hpp>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    try {
        // Optional argument supplies the relocated immutable bundle directory.
        const std::string root=argc>1?argv[1]:armkit::generated::affine_bundle;
        std::vector<float> x(4097), y(4099,-123.0f);
        // PreparedCall retains the operator and its workers even after this
        // local Operator facade goes away. Storage x/y remains caller-owned.
        auto call=[&]() {
            armkit::Operator op(root);
            const auto threads=[]() {
                size_t n=0; for (const auto& entry:std::filesystem::directory_iterator("/proc/self/task")) { (void)entry; ++n; }
                return n;
            };
            const auto before=threads();
            auto borrowed=op.contract().workers ? armkit::Operator::sharing(root,op) : op;
            if (threads()!=before) throw std::runtime_error("sharing created more worker threads");
            if (op.contract().workers) std::cout<<"ARMKIT_CPP_SHARED_POOL_PASS\n";
            auto input=op.input(0,x.data(),x.size()*sizeof(float));
            auto output=op.output(0,y.data(),4097*sizeof(float));
            bool rejected=false;
            try { auto bad=op.prepare({op.input(0,x.data(),4)}, {output}); }
            catch (const armkit::Error& e) { rejected=e.status==AKS_NATIVE_INVALID; }
            if (!rejected) throw std::runtime_error("undersized storage accepted");
            return borrowed.prepare({input},{output});
        }();
        for (int iteration=0; iteration<3; ++iteration) {
            for (size_t i=0;i<x.size();++i) x[i]=float(i+iteration);
            call();
            for (size_t i=0;i<x.size();++i)
                if (y[i]!=2*x[i]+1) throw std::runtime_error("wrong result");
            if (y[4097]!=-123.0f || y[4098]!=-123.0f) throw std::runtime_error("output guard changed");
        }
        auto moved=std::move(call);
        bool rejected=false;
        try { call(); } catch (const std::logic_error&) { rejected=true; }
        if (!rejected) throw std::runtime_error("moved-from call accepted");
        moved();
        moved.release();
        std::cout<<"ARMKIT_CPP_PASS\n";
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n'; return 1;
    }
}
