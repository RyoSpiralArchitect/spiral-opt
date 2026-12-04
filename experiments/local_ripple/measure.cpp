// Extend the frozen fork ledger with the selected local decision and its paid observations.
#include "../three_valleys/cases.hpp"
#include "selected.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

using Bytes=std::vector<unsigned char>;
void measure_case(const Objective&,int,Bytes&,Bytes&);
void append(Bytes&,const void*,size_t);
extern "C" unsigned char* SHA256(const unsigned char*,size_t,unsigned char*);

struct Sample { double x,y; };
using Features=std::array<double,4>;
static_assert(sizeof(double)==8 && std::endian::native==std::endian::little);

double read_double(const unsigned char* source) {
    uint64_t bits;
    std::memcpy(&bits,source,8);
    return std::bit_cast<double>(__builtin_bswap64(bits));
}

void write_double(Bytes& dest,double value) {
    uint64_t bits=__builtin_bswap64(std::bit_cast<uint64_t>(value));
    append(dest,&bits,sizeof(bits));
}

Features local_features(const unsigned char* history,bool cutoff_four,double spacing) {
    constexpr int budget=256;
    std::array<Sample,budget-1> paid;
    for (int i=0;i<budget-1;++i) {
        int index=i+(i>=budget-4 && cutoff_four ? 4 : 0);
        paid[i]={read_double(history+16*index),read_double(history+16*index+8)};
    }
    std::sort(paid.begin(),paid.end(),[](Sample a,Sample b){return a.x<b.x;});
    auto [low,high]=std::minmax_element(paid.begin(),paid.end(),[](Sample a,Sample b){return a.y<b.y;});
    if (low->y==high->y) return {};
    double factor=std::isfinite(high->y-low->y)?1.:.5;
    double span=high->y*factor-low->y*factor;
    int bottom=static_cast<int>(low-paid.begin());
    double backtrack=0.,rebound=0.,peak_curvature=0.,bottom_curvature=0.;
    std::array<double,2> near_x{}, near_slope{};
    for (int flank=0;flank<2;++flank) {
        int side=flank?1:-1;
        std::array<double,budget> xs{},slopes{},suffix{};
        int n=0;
        double prev_y=0.,peak=0.,magnitude=0.;
        for (int i=bottom+side;i>=0 && i<budget-1;i+=side) {
            double x=std::abs(paid[i].x-low->x)/spacing;
            if (x>radius) break;
            double step=x-xs[n];
            if (step<radius/64) continue;
            double y=(paid[i].y*factor-low->y*factor)/span;
            double slope=(y-prev_y)/step;
            if (n) peak_curvature=std::max(peak_curvature,2*std::abs(slope-slopes[n-1])/(x-xs[n-1]));
            backtrack=std::max(backtrack,peak-y);
            peak=std::max(peak,y);
            magnitude=std::max(magnitude,std::abs(slope));
            slopes[n]=slope;
            xs[++n]=x;
            prev_y=y;
        }
        if (!n) continue;
        near_x[flank]=xs[1];
        near_slope[flank]=slopes[0];
        if (n<3 || !magnitude) continue;
        suffix[n-1]=slopes[n-1];
        for (int j=n-2;j>=0;--j) suffix[j]=std::max(slopes[j],suffix[j+1]);
        double left_peak=slopes[0];
        for (int j=1;j<n-1;++j) {
            rebound=std::max(rebound,(std::min(left_peak,suffix[j+1])-slopes[j])/magnitude);
            left_peak=std::max(left_peak,slopes[j]);
        }
    }
    if (near_x[0] && near_x[1])
        bottom_curvature=2*(near_slope[0]+near_slope[1])/(near_x[0]+near_x[1]);
    return {backtrack,rebound,bottom_curvature,std::max(bottom_curvature,peak_curvature)};
}

Bytes local_block(const std::string& domain,uint64_t id,const std::array<double,13>& p,const char* witness) {
    const int first=domain=="familiar"?0:domain=="affine"?4:8;
    const int end=domain=="smooth"?9:first+4;
    static constexpr char tag[]="spiral-opt/local-ripple/block/v1";
    Bytes ledger,codes;
    ledger.reserve(112000);
    append(ledger,tag,sizeof(tag));
    append(ledger,selection,sizeof(selection));
    append(ledger,domain.c_str(),domain.size()+1);
    append(ledger,&id,sizeof(id));
    append(ledger,p.data(),sizeof(p));
    for (int family=first;family<end;++family) for (double width:{.015,.06}) for (int budget:{256,512}) {
        size_t at=ledger.size();
        Objective obj{p,family,width};
        measure_case(obj,budget,ledger,codes);
        size_t off=codes.size()-3;
        unsigned flags=codes[off] | unsigned(codes[off+1])<<8;
        bool height=flags&128, three=flags&256;
        bool checked=budget==256 && !height && three;
        Features values{};
        unsigned mask=0;
        if (checked) {
            auto [lo,hi]=obj.bounds();
            values=local_features(ledger.data()+at,flags&64,(hi-lo)/(budget-49));
            for (size_t j=0;j<std::size(keys);++j) if (values[keys[j]]>=cutoffs[j]) mask|=1u<<j;
        }
        bool local=budget==512?three:(height || mask);
        flags|=unsigned(local)<<10 | mask<<11 | unsigned(checked)<<13;
        codes[off+1]=static_cast<unsigned char>(flags>>8);
        append(ledger,codes.data()+off,3);
        if (checked) for (double value:values) write_double(ledger,value);
    }
    if (witness) {
        std::ofstream out(witness,std::ios::binary);
        out.write(reinterpret_cast<const char*>(ledger.data()),ledger.size());
        out.close();
        if (out.fail()) throw std::runtime_error("failed to write witness");
    }
    unsigned char digest[32];
    SHA256(ledger.data(),ledger.size(),digest);
    append(codes,digest,32);
    return codes;
}

int main(int argc,char** argv) {
    try {
        if (argc!=7 && argc!=8) throw std::runtime_error("measure DOMAIN PARAMS OUTPUT FIRST COUNT WORKERS [WITNESS]");
        std::string domain=argv[1];
        if (domain!="familiar" && domain!="affine" && domain!="smooth") throw std::runtime_error("unknown domain");
        int64_t first=std::stoll(argv[4]), count=std::stoll(argv[5]);
        int workers=std::stoi(argv[6]);
        if (first<0 || count<=0 || workers<1 || (argc==8 && count!=1)) throw std::runtime_error("invalid range");
        std::ifstream input(argv[2],std::ios::binary);
        std::ofstream output(argv[3],std::ios::binary);
        input.seekg(first*13*8);
        if (!input || !output) throw std::runtime_error("cannot open data");
        omp_set_num_threads(workers);
        for (int64_t start=0;start<count;start+=1024) {
            int n=static_cast<int>(std::min<int64_t>(1024,count-start));
            std::vector<std::array<double,13>> params(n);
            input.read(reinterpret_cast<char*>(params.data()),n*sizeof(params[0]));
            if (!input) throw std::runtime_error("truncated parameters");
            std::vector<Bytes> blocks(n);
            #pragma omp parallel for schedule(static)
            for (int i=0;i<n;++i) blocks[i]=local_block(domain,first+start+i,params[i],argc==8?argv[7]:nullptr);
            for (const auto& row:blocks) output.write(reinterpret_cast<const char*>(row.data()),row.size());
            if (!output) throw std::runtime_error("write failed");
        }
        output.close();
        if (!output) throw std::runtime_error("close failed");
    } catch (const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
}
