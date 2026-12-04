// Build on Linux with g++ -O3 -std=c++20 -fopenmp -ffp-contract=off -fno-builtin-pow measure.cpp -l:libcrypto.so.3 -o measure
#include "solver.hpp"
#include "cases.hpp"
#include <bit>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>

extern "C" unsigned char* SHA256(const unsigned char*, size_t, unsigned char*);
using Bytes=std::vector<unsigned char>;
using observed::Point;
using observed::require;
static_assert(std::endian::native==std::endian::little && sizeof(double)==8);

void append(Bytes& dest,const void* src,size_t n) {
    auto p=static_cast<const unsigned char*>(src);
    dest.insert(dest.end(),p,p+n);
}
void observation(Bytes& dest,Point p) {
    for (double value:{p.x,p.y}) {
        uint64_t wire=__builtin_bswap64(std::bit_cast<uint64_t>(value));
        append(dest,&wire,8);
    }
}
int category(double gap) {return gap<=.001 ? 2 : gap<=.01 ? 1 : 0;}

void measure_case(const Objective& obj,int budget,Bytes& ledger,Bytes& codes) {
    const auto [l,h]=obj.bounds();
    int calls=0;
    auto pay=[&](double x){++calls;return obj(x);};
    observed::State base(l,h,budget);
    base.scout(pay);
    for (int j=0;j<44;++j) base.step(pay,false);
    int cutoff=base.cutoff();
    for (int i=0;i<base.calls;++i) observation(ledger,base.history[i]);
    observed::LastChoice choice{};
    Point native{};
    double prefix_best=INFINITY;
    unsigned flags=0;
    for (int k:{2,4}) {
        auto arm=base;
        for (int j=0;j<4;++j) {
            if (j==4-k) arm.reopen(false);
            if (j==3 && k==cutoff) {
                choice=arm.choice();
                prefix_best=arm.best;
            }
            arm.step(pay,j>=4-k);
            observation(ledger,arm.history[arm.calls-1]);
        }
        require(arm.calls==budget,"wrong per-arm budget");
        flags|=category(obj.gap(arm.best))<<(k==2?0:2);
        if (k==cutoff) native=arm.history[arm.calls-1];
    }
    bool distinct=std::isfinite(choice.v) && choice.v!=native.x;
    Point v=distinct?Point{choice.v,pay(choice.v)}:native;
    observation(ledger,v);
    require(calls==budget+4+int(distinct),"wrong physical fork budget");
    flags|=category(obj.gap(std::min(prefix_best,v.y)))<<4;
    bool gate=choice.height || choice.count>=3;
    flags|=unsigned(cutoff==4)<<6 | unsigned(choice.height)<<7 | unsigned(gate)<<8 | unsigned(distinct)<<9;
    unsigned char record[3]={static_cast<unsigned char>(flags),static_cast<unsigned char>(flags>>8),choice.count};
    append(codes,record,3);
    append(ledger,record,3);
}

Bytes block(const std::string& domain,uint64_t id,const std::array<double,13>& p,const char* witness=nullptr) {
    const int first=domain=="familiar"?0:domain=="affine"?4:8;
    const int end=domain=="smooth"?9:first+4;
    static constexpr char tag[]="spiral-opt/three-valleys/block/v1";
    Bytes ledger,codes;
    ledger.reserve(110000);
    append(ledger,tag,sizeof(tag));
    append(ledger,domain.c_str(),domain.size()+1);
    append(ledger,&id,sizeof(id));
    append(ledger,p.data(),sizeof(p));
    for (int family=first;family<end;++family)
        for (double width:{.015,.06})
            for (int budget:{256,512}) measure_case(Objective{p,family,width},budget,ledger,codes);
    if (witness) {
        std::ofstream file(witness,std::ios::binary);
        file.write(reinterpret_cast<const char*>(ledger.data()),ledger.size());
        file.close();
        require(!file.fail(),"write witness");
    }
    unsigned char digest[32];
    SHA256(ledger.data(),ledger.size(),digest);
    append(codes,digest,32);
    return codes;
}

int main(int argc,char** argv) {
    try {
        require(argc==7 || argc==8,"usage: measure domain params output first count workers [one-block witness]");
        std::string domain=argv[1];
        require(domain=="familiar" || domain=="affine" || domain=="smooth","unknown domain");
        int64_t first=std::stoll(argv[4]),count=std::stoll(argv[5]);
        int workers=std::stoi(argv[6]);
        require(argc!=8 || count==1,"witness needs one block");
        require(first>=0 && count>0 && workers>0,"invalid range or workers");
        std::ifstream input(argv[2],std::ios::binary);
        std::ofstream output(argv[3],std::ios::binary);
        input.seekg(first*13*8);
        require(input.good() && output.good(),"open files");
        omp_set_num_threads(workers);
        for (int64_t start=0;start<count;start+=1024) {
            int n=static_cast<int>(std::min<int64_t>(count-start,1024));
            std::vector<std::array<double,13>> params(n);
            input.read(reinterpret_cast<char*>(params.data()),n*sizeof(params[0]));
            require(input.good(),"missing input centers");
            std::vector<Bytes> result(n);
            #pragma omp parallel for schedule(static)
            for (int i=0;i<n;++i) result[i]=block(domain,first+start+i,params[i],argc==8?argv[7]:nullptr);
            for (auto& row:result) output.write(reinterpret_cast<const char*>(row.data()),row.size());
            require(output.good(),"failed to write results");
        }
        output.close();
        require(!output.fail(),"failed to finish results");
    } catch (const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
}
