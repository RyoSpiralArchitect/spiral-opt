// Reuse the locked parent and change only the 206 interior scout coordinates.
#include "../three_valleys/solver.hpp"
#include "../three_valleys/cases.hpp"
#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>
#include <unistd.h>

using observed::Point;
using observed::State;
using observed::require;
using Bytes = std::vector<unsigned char>;
using Digest = std::array<unsigned char,32>;
using Params = std::array<double,13>;
using Evidence = std::array<double,6>;
namespace fs = std::filesystem;
extern "C" unsigned char* SHA256(const unsigned char*, size_t, unsigned char*);
constexpr std::array<int,4> ticks{0,-1,1,2};

template<class F> void scout(State& state, const F& fun, int tick) {
    if (tick==0) { state.scout(fun); return; }
    const int last=state.n-1;
    for (int i=0;i<=last;++i) {
        double x=i==0 ? state.low : i==last ? state.high :
                 state.low+state.span*((i+double(tick)/4)/last);
        state.grid[i]=x;
        state.points[i]={x,fun(x)};
        state.paid(state.points[i]);
    }
    // Interior intervals keep their original width bin. Put the two unequal
    // boundary gaps through the same width-ranked queue as subdivided gaps.
    for (int j:{0,last-1}) {
        state.split[j]=true;
        state.push_gap(state.grid[j],state.grid[j+1],state.order.rank[j]);
    }
    state.size=state.n;
    state.reopen(true);
}
#include "paid.hpp"

struct Slope {
    std::uint32_t center;
    unsigned char phase,cell,code,flags;
    std::array<double,12> geometry{};
};
static_assert(sizeof(Slope)==104 && offsetof(Slope,geometry)==8);
struct Result {
    unsigned char code=0, flags=0;
    Slope slope{};
};

Result evaluate(const Params& p, unsigned center, int pi, int cell, Bytes& record) {
    record.clear();
    int family=cell/2;
    double width=cell%2 ? .06 : .015;
    Result r;
    if (family==2) r.code=pay_case(Objective{p,3,width},record,ticks[pi]);
    else r.code=pay_case([&](double x){
        double u=(x-p[0])/width, t=(x-p[2])/p[3];
        return std::min({1.-std::exp(-x*x),std::pow(t,2.)-.4,(family==0?std::abs(u):u*u)-1.});
    },record,ticks[pi]);
    bool curvature=r.code&32, veto=r.code&64, bilateral=r.code&128;
    r.flags=curvature&&(!veto||bilateral);
    if (!veto || bilateral) return r;
    require(curvature && (r.code&16),"unexpected veto");
    auto data=record.data();
    double v=read_double(data+256*16);
    auto features=plateau_features(data,v);
    if (protects(features)) { r.flags=1; return r; }
    auto profile=short_profile(data,v,features);
    if (accepted_depth(profile) || (profile.status==4 && profile.initial[1]<6.5 &&
        profile.runs[1][1]==0. && profile.runs[1][0]>=6.744140625 && profile.runs[1][0]<6.748046875)) {
        r.flags=1;
        return r;
    }
    if (profile.status!=3) return r;
    std::array<Point,255> pts;
    for (int j=0;j<255;++j) pts[j]={read_double(data+16*j),read_double(data+16*j+8)};
    std::sort(pts.begin(),pts.end(),[](Point a,Point b){ return a.x<b.x; });
    int i=std::min_element(pts.begin(),pts.end(),[](Point a,Point b){ return a.y<b.y; })-pts.begin();
    int toward=v>pts[i].x ? 1 : -1;
    int side=profile.side ? -toward : toward;
    Point l=pts[i-1], b=pts[i], h=pts[i+1], n=pts[i+2*side], f=pts[i+3*side];
    double inner=std::max((l.y-b.y)/(b.x-l.x),(h.y-b.y)/(h.x-b.x));
    double raw=(f.y-n.y)/std::abs(f.x-n.x)/inner;
    double normalized=std::copysign(profile.initial[2], f.y-n.y);
    require(std::isfinite(raw) && std::isfinite(normalized) && inner>0 && f.y!=n.y,"invalid paid secants");
    r.flags=2 | ((fine_low<normalized && normalized<=fine_high)?4:0) |
             ((raw_low<=raw && raw<=raw_high)?8:0);
    r.slope={center,static_cast<unsigned char>(pi),static_cast<unsigned char>(cell),r.code,r.flags,
             {normalized,raw,l.x,l.y,b.x,b.y,h.x,h.y,n.x,n.y,f.x,f.y}};
    return r;
}

constexpr char center_tag[]="spiral-opt/phase-slope/center/v1";
constexpr char group_tag[]="spiral-opt/phase-slope/group/v1";
constexpr size_t observations=257*16;
struct Center {
    std::array<unsigned char,48> scores{};
    std::vector<Slope> slopes;
    Digest digest{};
};
Center measure_center(const Params& p,unsigned idx) {
    Center item;
    Bytes commitment,record;
    commitment.reserve(101000);record.reserve(4600);
    append(commitment,center_tag,sizeof(center_tag));append(commitment,p.data(),sizeof(p));
    for (int pi=0;pi<4;++pi) for (int cell=0;cell<6;++cell) {
        auto outcome=evaluate(p,idx,pi,cell,record);
        int pos=2*(pi*6+cell);
        item.scores[pos]=outcome.code;item.scores[pos+1]=outcome.flags;
        commitment.push_back(static_cast<unsigned char>(ticks[pi]));commitment.push_back(cell);
        append(commitment,item.scores.data()+pos,2);
        append(commitment,record.data(),observations);
        if (outcome.flags&2) {
            item.slopes.push_back(outcome.slope);
            append(commitment,&outcome.slope,sizeof(Slope));
        }
    }
    SHA256(commitment.data(),commitment.size(),item.digest.data());
    return item;
}

void panel(std::string name,std::string params,std::string out,uint64_t first,uint64_t count) {
    require(first%64==0 && count%64==0 && count>0 && first+count<=UINT32_MAX,"invalid slice");
    require(fs::file_size(params)>=(first+count)*sizeof(Params),"short parameter stream");
    std::ifstream input(params,std::ios::binary);input.seekg(first*sizeof(Params));
    std::string temp=out+"."+std::to_string(getpid());
    std::ofstream ledger(temp+".ledger",std::ios::binary),slopes(temp+".slopes",std::ios::binary);
    for (uint64_t at=0;at<count;at+=512) {
        int n=std::min<uint64_t>(512,count-at);
        std::vector<Params> block(n);
        input.read(reinterpret_cast<char*>(block.data()),n*sizeof(Params));require(input.good(),"read parameters");
        std::vector<Center> rows(n);
        #pragma omp parallel for schedule(static)
        for (int j=0;j<n;++j) rows[j]=measure_center(block[j],first+at+j);
        for (int g=0;g<n;g+=64) {
            Bytes hashes;
            append(hashes,group_tag,sizeof(group_tag));
            append(hashes,name.c_str(),name.size()+1);
            uint64_t first_id=first+at+g;append(hashes,&first_id,sizeof(first_id));
            for (int j=g;j<g+64;++j) {
                auto& c=rows[j];
                ledger.write(reinterpret_cast<const char*>(c.scores.data()),c.scores.size());
                if (!c.slopes.empty()) slopes.write(reinterpret_cast<const char*>(c.slopes.data()),c.slopes.size()*sizeof(Slope));
                append(hashes,c.digest.data(),c.digest.size());
            }
            Digest digest;SHA256(hashes.data(),hashes.size(),digest.data());
            ledger.write(reinterpret_cast<const char*>(digest.data()),digest.size());
        }
    }
    ledger.close();slopes.close();require(ledger.good() && slopes.good(),"write panel");
    fs::rename(temp+".slopes",out+".slopes");fs::rename(temp+".ledger",out+".ledger");
}

// The historical input contains one cell byte followed by the original 104 parameter bytes.
void traces(std::string input_path,std::string out) {
    require(fs::file_size(input_path)%105==0,"historical row size");
    std::ifstream in(input_path,std::ios::binary);
    std::string tmp=out+".pending";
    std::ofstream file(tmp,std::ios::binary);
    for (unsigned j=0;j<fs::file_size(input_path)/105;++j) {
        int cell=in.get();Params p;in.read(reinterpret_cast<char*>(p.data()),sizeof(p));
        require(cell>=0 && cell<6 && in.good(),"historical row");
        for (int pi=0;pi<4;++pi) {
            Bytes record;auto r=evaluate(p,j,pi,cell,record);
            file.put(r.code);file.put(r.flags);
            Digest prefix;SHA256(record.data(),255*16,prefix.data());
            file.write(reinterpret_cast<const char*>(prefix.data()),prefix.size());
            file.write(reinterpret_cast<const char*>(r.slope.geometry.data()),12*sizeof(double));
            file.write(reinterpret_cast<const char*>(record.data()+255*16),32); // big-endian observations
            double best=INFINITY;
            for (int k=0;k<255;++k) best=std::min(best,read_double(record.data()+16*k+8));
            for (int k:{255,256}) {
                double gap=std::max(0.,1.+std::min(best,read_double(record.data()+16*k+8)));
                file.write(reinterpret_cast<const char*>(&gap),sizeof(gap));
            }
        }
    }
    file.close();require(file.good(),"write historical traces");fs::rename(tmp,out);
}

int main(int argc,char** argv) {
    try {
        if (argc==4 && std::string(argv[1])=="trace") traces(argv[2],argv[3]);
        else {
            require(argc==7,"measure PANEL PARAMS OUT FIRST COUNT WORKERS | measure trace INPUT OUT");
            int jobs=std::stoi(argv[6]);require(jobs>0,"workers");omp_set_num_threads(jobs);
            panel(argv[1],argv[2],argv[3],std::stoull(argv[4]),std::stoull(argv[5]));
        }
    } catch (const std::exception& e) { std::cerr<<e.what()<<"\n";return 1; }
}
