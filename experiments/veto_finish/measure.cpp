// Each case extends the previous physical ledger. Endpoint outcomes never enter the veto.
#include "../three_valleys/cases.hpp"
#include "veto.hpp"
#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

using Bytes = std::vector<unsigned char>;
using Evidence = std::array<double,6>;
void measure_case(const Objective&,int,Bytes&,Bytes&);
void append(Bytes&,const void*,size_t);
double read_double(const unsigned char*);
void write_double(Bytes&,double);
std::array<double,4> local_features(const unsigned char*,bool,double);
extern "C" unsigned char* SHA256(const unsigned char*,size_t,unsigned char*);
static_assert(std::endian::native==std::endian::little && sizeof(double)==8);

Evidence veto_features(const unsigned char* history,bool four,double parent,double v) {
    struct Point { double x,y; };
    std::array<Point,255> pts;
    for(int i=0;i<255;++i) {
        int pos=i+(four && i>=252?4:0);
        pts[i]={read_double(history+16*pos),read_double(history+16*pos+8)};
    }
    std::sort(pts.begin(),pts.end(),[](auto a,auto b){ return a.x<b.x; });
    auto [low,high]=std::minmax_element(pts.begin(),pts.end(),[](auto a,auto b){ return a.y<b.y; });
    int i=static_cast<int>(low-pts.begin());
    if(i==0 || i==254) throw std::logic_error("eligible V needs an interior minimum");
    double left=pts[i-1].x,bottom=low->x,right=pts[i+1].x,width=right-left;
    double factor=std::isfinite(high->y-low->y)?1.:.5, span=high->y*factor-low->y*factor;
    auto height=[&](int j){ return (pts[j].y*factor-low->y*factor)/span; };
    auto agreement=[&](int side){
        int j=i+side,k=i+2*side;
        if(k<0 || k>=255) return 0.;
        double rise=height(k)-height(j);
        if(rise<=0.) return 0.;
        double a=std::abs(pts[j].x-bottom),b=std::abs(pts[k].x-pts[j].x),scale=std::max(a,b);
        double inner=height(j)*(b/scale),outer=rise*(a/scale);
        return std::max(inner,outer)>0.?std::min(inner,outer)/std::max(inner,outer):0.;
    };
    double u=(bottom-left)/width,w=(right-bottom)/width,sl=height(i-1)*w,sr=height(i+1)*u;
    double total=sl+sr,q=total?u+.5*(w*(sl/total)-u*(sr/total)):u;
    double p=std::clamp((parent-left)/width,-1.,2.),z=(v-left)/width;
    double dv=std::abs(z-q),dp=std::abs(p-q);
    int side=v>bottom?1:-1;
    return {agreement(side),agreement(-side),std::max(sl,sr)>0.?std::min(sl,sr)/std::max(sl,sr):0.,
            std::min(1.,std::abs(p-z)),dv+dp>0.?dv/(dv+dp):.5,std::min(1.,std::abs(p-u))};
}

Bytes block_record(const std::string& domain,uint64_t idx,const std::array<double,13>& params) {
    const int first=domain=="familiar"?0:domain=="affine"?4:8;
    const int end=domain=="smooth"?9:first+4;
    static constexpr char tag[]="spiral-opt/veto-finish/block/v1";
    Bytes ledger,codes;
    ledger.reserve(114000);
    append(ledger,tag,sizeof(tag));
    append(ledger,selection_hash,sizeof(selection_hash));
    append(ledger,domain.c_str(),domain.size()+1);
    append(ledger,&idx,sizeof(idx)); append(ledger,params.data(),sizeof(params));
    for(int f=first;f<end;++f) for(double width:{.015,.06}) for(int budget:{256,512}) {
        size_t start=ledger.size();
        Objective obj{params,f,width};
        measure_case(obj,budget,ledger,codes);
        size_t record=codes.size()-3;
        unsigned flags=codes[record] | (unsigned(codes[record+1])<<8);
        bool four=flags&64,h=flags&128,g=flags&256,distinct=flags&512,check=budget==256&&!h&&g;
        std::array<double,4> curvature{};
        bool reopened=false;
        if(check) {
            auto [lo,hi]=obj.bounds();
            curvature=local_features(ledger.data()+start,four,(hi-lo)/(budget-49));
            reopened=curvature[3]>=64.;
        }
        bool old=budget==512?g:(h||reopened);
        flags|=unsigned(old)<<10 | unsigned(reopened)<<11 | unsigned(check)<<13;
        codes[record+1]=static_cast<unsigned char>(flags>>8);
        append(ledger,codes.data()+record,3);
        if(check) for(double value:curvature) write_double(ledger,value);
        bool eligible=reopened&&distinct, veto=false;
        Evidence features{};
        if(eligible) {
            const auto* prefix=ledger.data()+start;
            double parent=read_double(prefix+16*(budget-1+(four?4:0)));
            double v=read_double(prefix+16*(budget+4));
            features=veto_features(prefix,four,parent,v);
            veto=std::size(metric)>0;
            for(size_t j=0;j<std::size(metric);++j)
                veto &= ge[j]?features[metric[j]]>=threshold[j]:features[metric[j]]<=threshold[j];
        }
        flags |= unsigned(veto)<<14;
        codes[record+1]=static_cast<unsigned char>(flags>>8);
        append(ledger,codes.data()+record,3);
        if(eligible) for(double value:features) write_double(ledger,value);
    }
    unsigned char digest[32];
    SHA256(ledger.data(),ledger.size(),digest);
    append(codes,digest,sizeof(digest));
    return codes;
}

int main(int argc,char** argv) {
    try {
        if(argc!=7) throw std::runtime_error("measure DOMAIN PARAMS OUTPUT FIRST COUNT WORKERS");
        std::string domain=argv[1];
        if(domain!="affine" && domain!="smooth" && domain!="familiar") throw std::runtime_error("unknown domain");
        int64_t first=std::stoll(argv[4]),count=std::stoll(argv[5]);
        int workers=std::stoi(argv[6]);
        if(first<0 || count<1 || workers<1) throw std::runtime_error("invalid range");
        std::ifstream input(argv[2],std::ios::binary);
        std::ofstream output(argv[3],std::ios::binary);
        input.seekg(first*104);
        if(!input || !output) throw std::runtime_error("cannot open data");
        omp_set_num_threads(workers);
        for(int64_t j=0;j<count;j+=1024) {
            int n=static_cast<int>(std::min<int64_t>(1024,count-j));
            std::vector<std::array<double,13>> params(n);
            input.read(reinterpret_cast<char*>(params.data()),n*sizeof(params[0]));
            if(!input) throw std::runtime_error("truncated inputs");
            std::vector<Bytes> rows(n);
            #pragma omp parallel for schedule(static)
            for(int i=0;i<n;++i) rows[i]=block_record(domain,first+j+i,params[i]);
            for(const auto& row:rows) output.write(reinterpret_cast<const char*>(row.data()),row.size());
        }
        output.close();
        if(!output) throw std::runtime_error("failed to write records");
    } catch(const std::exception& ex) { std::cerr<<ex.what()<<"\n"; return 1; }
}
