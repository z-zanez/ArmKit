// Ordinary host API must select layouts without an application-side branch.
#include <armkit/runtime.hpp>
#include <linux/prctl.h>
#include <sys/prctl.h>
#include <cstdio>

static void exercise(const armkit::Operator& op) {
    std::vector<float> a(238), b(238), c(238), out(231, -13579.f);
    for (int reversed=0; reversed<2; ++reversed) {
        for (int row=0; row<7; ++row) for (int col=0; col<34; ++col) {
            const int index=row*34+(reversed ? 33-col : col);
            a[index]=float(col); b[index]=2.f; c[index]=3.f;
        }
        const std::vector<int64_t> strides{34,reversed ? -1 : 1};
        const uint64_t offset=reversed ? 132 : 0;
        auto call=op.prepare({op.tensor(false,0,a.data(),952,false,offset,strides),
                              op.tensor(false,1,b.data(),952,false,offset,strides),
                              op.tensor(false,2,c.data(),952,false,offset,strides)},
                             {op.output(0,out.data(),924)});
        for (int repeat=0; repeat<3; ++repeat) {
            call();
            for (float value:out) if (value!=5.f) throw std::runtime_error("incorrect stencil");
        }
    }
}

int main(int argc,char** argv) {
    try {
        if (argc!=3 || prctl(PR_SVE_SET_VL,64,0,0,0)<0) return 2;
        armkit::Operator op(argv[1]);
        exercise(op);
        armkit::ExecutionContext context({argv[2],argv[1]});
        if (context.workers()!=0) return 3;
        exercise(context.at(1));
        auto independent=armkit::Operator::sharing(argv[1],context.at(0));
        exercise(independent);
        std::puts("CPP_AUTOMATIC_LAYOUT_PASS");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr,"%s\n",error.what());
        return 1;
    }
}
