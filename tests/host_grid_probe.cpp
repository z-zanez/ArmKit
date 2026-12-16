#include <armkit/runtime.hpp>
#include <iostream>

int main(int argc, char** argv) {
    try {
        if (argc != 2) return 2;
        auto op = armkit::Operator::open_host(argv[1]);
        float a[6], b[12], out[48]{}, duplicate[48]{};
        armkit::TensorView x(a,sizeof(a),AKS_F32,{2,3},false);
        armkit::TensorView y(b,sizeof(b),AKS_F32,{3,4},false);
        armkit::TensorView z(out,sizeof(out),AKS_F32,{2,3,2,4},true);
        armkit::TensorView copy(duplicate,sizeof(duplicate),AKS_F32,{2,3,2,4},true);
        auto call=op.prepare({x,y},{z,copy});
        for (int round=0;round<2;++round) {
            for(int i=0;i<6;++i) a[i]=i+1+round;
            for(int i=0;i<12;++i) b[i]=i-round;
            call.run_parallel(round+1);
            for (int i=0;i<48;++i) {
                int row=(i/4)%2, col=i%4;
                float expected=i/24;
                for (int k=0;k<3;++k) expected+=a[row*3+k]*b[k*4+col];
                if (out[i]!=expected || duplicate[i]!=expected) return 3;
            }
        }
        float next_a[7], next_out[49], next_copy[49];
        for(int i=0;i<6;++i) next_a[i+1]=a[i]+5;
        std::vector<float> original(out,out+48);
        std::vector<aks_storage_binding> roots={
            {next_a,sizeof(next_a),sizeof(float),0},{b,sizeof(b),0,0},
            {next_out,sizeof(next_out),sizeof(float),1},{next_copy,sizeof(next_copy),sizeof(float),1}};
        call.rebind(roots);
        for(int round=0;round<2;++round) {
            if(round) {
                roots.back().storage_bytes-=sizeof(float);
                roots.front()={a,sizeof(a),0,0};
                try {call.rebind(roots); return 4;}
                catch(const armkit::Error& e){if(e.status!=AKS_NATIVE_INVALID) return 5;}
            }
            std::fill(next_out,next_out+49,-999);
            std::fill(next_copy,next_copy+49,-999);
            call.run_parallel(2);
            for(int i=0;i<48;++i) {
                float expected=i/24;
                for(int k=0;k<3;++k) expected+=next_a[1+(i/4%2)*3+k]*b[k*4+i%4];
                if(next_out[i+1]!=expected || next_copy[i+1]!=expected ||
                   out[i]!=original[i] || duplicate[i]!=original[i]) return 6;
            }
            if(next_out[0]!=-999 || next_copy[0]!=-999) return 7;
        }
        std::cout<<"HOST_GRID_OK phases="<<call.phases()<<'\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
