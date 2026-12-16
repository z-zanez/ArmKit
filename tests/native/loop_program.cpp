#include "loop_program.h"
#include <iostream>

static void check(bool value) { if (!value) throw std::runtime_error("loop check failed"); }
static int copy_plus(void **inputs, void **outputs, const int64_t *strides, void *) {
    const auto x=static_cast<int *>(inputs[0]);
    auto y=static_cast<int *>(outputs[0]);
    *y=*x+(int)strides[0];
    return 0;
}
static aks_loop_node stage(const aks_loop_task *task) { return {0, 0, 0, 0, 0, task, 1, 2}; }
static aks_loop_node begin(uint32_t axis, uint64_t count, int64_t start=0, int64_t step=1) {
    return {1, axis, count, start, step, nullptr, 0, 0};
}
static aks_loop_node end() { return {2, 0, 0, 0, 0, nullptr, 0, 0}; }
static bool invalid(const std::vector<aks_loop_node> &nodes, uint32_t axes) {
    try { aks_detail::loop_program program(nodes.data(), nodes.size(), axes); }
    catch (const std::invalid_argument &) { return true; }
    return false;
}

int main() {
    try {
        int input[12], output[12];
        for (int i=0; i<12; ++i) { input[i]=i; output[i]=-1; }
        void *inputs[]={input}, *outputs[]={output+3};
        int64_t stride[]={7}, delta[]={16,4,16,-4};
        aks_loop_task task={{copy_plus,inputs,outputs,stride,nullptr},1,1,1,delta};
        auto nodes=std::vector<aks_loop_node>{begin(0,3),begin(1,4),stage(&task),end(),end()};
        aks_detail::loop_program program(nodes.data(),nodes.size(),2);
        check(program.total()==12 && program.needs_caller());
        // All preparation metadata is owned, not borrowed from these arrays.
        stride[0]=91; delta[0]=400; inputs[0]=nullptr; nodes[0].count=0;
        for (int run=0; run<2; ++run) {
            program.reset();
            aks_stage current{};
            unsigned count=0;
            while (program.next(current)) {
                check(current.count==1 && current.policy==2);
                const auto &call=current.tasks[0];
                check(!call.function(call.inputs,call.outputs,call.strides,call.workspace));
                ++count;
            }
            check(count==12);
            for (int row=0; row<3; ++row) for (int col=0; col<4; ++col)
                check(output[row*4+col]==input[row*4+3-col]+7);
            for (int i=0; i<12; ++i) input[i]+=20;
        }
        inputs[0]=input; stride[0]=7; delta[0]=16;
        auto reverse=std::vector<aks_loop_node>{begin(0,3,2,-1),begin(1,4,3,-1),stage(&task),end(),end()};
        aks_detail::loop_program reverse_program(reverse.data(),reverse.size(),2);
        aks_stage current{};
        check(reverse_program.next(current));
        check(current.tasks[0].inputs[0]==input+11 && current.tasks[0].outputs[0]==output+8);
        check(invalid({end()},2));
        check(invalid({begin(0,1)},2));
        check(invalid({begin(0,1),begin(0,1),end(),end()},2));
        check(invalid({stage(&task)},2));
        check(invalid({begin(64,1),end()},64));
        check(invalid({},65));
        check(invalid({begin(0,3,INT64_MAX,1),end()},2));
        check(invalid({begin(0,3,INT64_MIN,-1),end()},2));
        check(invalid({begin(0,UINT64_MAX,0,0),begin(1,2,0,0),stage(&task),end(),end()},2));
        int64_t stationary[]={0,0,0,0};
        task.deltas=stationary;
        auto huge=std::vector<aks_loop_node>{begin(0,UINT64_MAX,0,0),stage(&task),end()};
        aks_detail::loop_program large(huge.data(),huge.size(),2);
        check(large.total()==UINT64_MAX && large.next(current));
        auto empty=std::vector<aks_loop_node>{begin(0,UINT64_MAX,0,0),begin(1,0),stage(&task),end(),end()};
        aks_detail::loop_program no_work(empty.data(),empty.size(),2);
        check(no_work.total()==0 && !no_work.next(current));
        outputs[0]=reinterpret_cast<void *>(UINTPTR_MAX-1);
        int64_t overflow[]={0,0,4,0}; task.deltas=overflow;
        check(invalid({begin(0,2),stage(&task),end()},2));
        outputs[0]=reinterpret_cast<void *>(1); overflow[2]=-4;
        check(invalid({begin(0,2),stage(&task),end()},2));
        outputs[0]=output; overflow[2]=INT64_MAX;
        check(invalid({begin(0,3),stage(&task),end()},2));
        task.task.function=nullptr;
        check(invalid({begin(0,1),stage(&task),end()},2));
        std::cout << "LOOP_PROGRAM_HOST_PASS nested=1 copied=1 negative=1 replay=2 invalid=12 bounded=1\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
