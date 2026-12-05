// Independently find every exterior-band case, including ties at both targets.
#include "../three_valleys/solver.hpp"
#include "../three_valleys/cases.hpp"
#include <bit>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>

using Params = std::array<double,13>;
using Group = std::array<unsigned char,848>;
using Mask = std::array<unsigned char,48>;
using observed::State;
using observed::require;

bool in_band(const State& s,double v) {
    auto first=s.points.begin(), end=first+s.size;
    auto best=std::min_element(first,end,[](auto a,auto b){return a.y<b.y;});
    int i=static_cast<int>(best-first);
    if(i<3 || i+3>=s.size) return false;
    double w=s.points[i+1].x-s.points[i-1].x;
    double yscale=s.highest-best->y;
    auto x=[&](int j){return (s.points[j].x-best->x)/w;};
    auto y=[&](int j){return (s.points[j].y-best->y)/yscale;};
    double steep=std::max(y(i-1)/-x(i-1),y(i+1)/x(i+1));
    if(!(steep>0.)) return false;
    auto half=[&](int sign){return y(i+2*sign)/steep+std::abs((v-best->x)/w);};
    auto span=[&](int sign,int count){return std::abs(x(i+(2+count)*sign)-x(i+2*sign))/half(sign);};
    if(y(i-2)<=0. || y(i+2)<=0.) return false;
    double left=span(-1,1),right=span(1,1);
    if(left==right) return false;
    int longer=left>right?-1:1,shorter=-longer;
    if(std::max(left,right)<4. || std::min(left,right)>=6.5) return false;
    int fourth=i+4*shorter;
    if(fourth<0 || fourth>=s.size) return false;
    if(y(i+2*longer)!=y(i+3*longer) || y(i+2*shorter)!=y(i+3*shorter) ||
       y(i+3*shorter)!=y(fourth)) return false;
    double reach=span(shorter,2);
    return 6.5<=reach && reach<7.;
}

int category(double y) {double gap=std::max(0.,y+1.);return int(gap<=.01)+int(gap<=.001);}

template<class F> bool check(F objective,unsigned code) {
    State s(-16.,16.,256);
    s.scout(objective);
    for(int j=0;j<44;++j) s.step(objective,false);
    int k=s.cutoff();
    for(int j=0;j<3;++j) {
        if(j==4-k) s.reopen(false);
        s.step(objective,j>=4-k);
    }
    require(s.calls==255 && s.size==255,"paid prefix count");
    auto offer=s.choice();
    require(std::isfinite(offer.v),"missing vetoed V");
    bool band=in_band(s,offer.v);
    double best=s.best;
    s.step(objective,true);
    require(s.calls==256 && s.history[255].x!=offer.v,"endpoint count");
    require(unsigned(category(s.best)|(category(std::min(best,objective(offer.v)))<<2))==(code&15),"parent scores differ");
    return band;
}

Mask scan(const Group& g,const Params* params) {
    Mask output{};
    for(int k=0;k<384;++k) {
        unsigned code=g[k];
        if((code&240)!=112 || ((g[384+k/8]>>(k%8))&1) || g[432+k]!=0) continue;
        int cell=k%6,family=cell/2;
        double width=cell%2?.06:.015;
        const auto& p=params[k/6];
        bool allowed;
        if(family==2) allowed=check(Objective{p,3,width},code);
        else allowed=check([&](double x) {
            double u=(x-p[0])/width,t=(x-p[2])/p[3];
            return std::min({1.-std::exp(-x*x),std::pow(t,2.)-.4,(family==0?std::abs(u):u*u)-1.});
        },code);
        output[k/8]|=static_cast<unsigned char>(allowed)<<(k%8);
    }
    return output;
}

int main(int argc,char** argv) {
    try {
        require(argc==5,"scan PARENT.bin PARAMS OUT WORKERS");
        static_assert(std::endian::native==std::endian::little);
        const auto bytes=std::filesystem::file_size(argv[1]);
        require(bytes%sizeof(Group)==0 && std::filesystem::file_size(argv[2])==bytes/sizeof(Group)*64*sizeof(Params),"input sizes");
        std::ifstream cases(argv[1],std::ios::binary),params(argv[2],std::ios::binary);
        std::string dest=argv[3];std::ofstream out(dest+".pending",std::ios::binary);
        require(cases.good() && params.good() && out.good(),"open streams");
        int workers=std::stoi(argv[4]);require(workers>0,"workers");omp_set_num_threads(workers);
        constexpr int batch=256;
        std::vector<Group> rows(batch);std::vector<Params> par(batch*64);std::vector<Mask> masks(batch);
        for(std::uintmax_t block=0;block<bytes/sizeof(Group);block+=batch) {
            int n=std::min<std::uintmax_t>(batch,bytes/sizeof(Group)-block);
            cases.read(reinterpret_cast<char*>(rows.data()),n*sizeof(Group));
            params.read(reinterpret_cast<char*>(par.data()),n*64*sizeof(Params));
            require(cases.good() && params.good(),"short read");
            #pragma omp parallel for schedule(static)
            for(int j=0;j<n;++j) masks[j]=scan(rows[j],par.data()+j*64);
            out.write(reinterpret_cast<char*>(masks.data()),n*sizeof(Mask));
        }
        out.close();require(!out.fail(),"write failed");std::filesystem::rename(dest+".pending",dest);
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
