// The five 256-call arms share their paid prefix and have at most two final coordinates.
#include "../three_valleys/solver.hpp"
#include "../three_valleys/cases.hpp"
#include "bilateral.hpp"
#include <bit>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <string>
#include <vector>

using Bytes = std::vector<unsigned char>;
using Digest = std::array<unsigned char,32>;
using Params = std::array<double,13>;
using observed::Point;
using observed::require;
void append(Bytes&,const void*,size_t);
void observation(Bytes&,Point);
void write_double(Bytes&,double);
int category(double);
std::array<double,4> local_features(const unsigned char*,bool,double);
std::array<double,6> veto_features(const unsigned char*,bool,double,double);
extern "C" unsigned char* SHA256(const unsigned char*,size_t,unsigned char*);
static_assert(std::endian::native==std::endian::little && sizeof(double)==8);

struct Segment { double rise,width; };

double slope_match(Segment a,Segment b) {
    if(std::min({a.rise,b.rise,a.width,b.width})<=0.) return 0.;
    double scale=std::max(a.width,b.width);
    double u=a.rise*(b.width/scale),v=b.rise*(a.width/scale);
    return std::max(u,v)>0.?std::min(u,v)/std::max(u,v):0.;
}

std::array<double,16> bilateral_features(const Point* history,double v) {
    std::array<Point,255> pts;
    std::copy_n(history,pts.size(),pts.begin());
    std::sort(pts.begin(),pts.end(),[](auto a,auto b){return a.x<b.x;});
    auto [lo,hi]=std::minmax_element(pts.begin(),pts.end(),[](auto a,auto b){return a.y<b.y;});
    int i=static_cast<int>(lo-pts.begin()),toward=v>lo->x?1:-1;
    double factor=std::isfinite(hi->y-lo->y)?1.:.5,span=hi->y*factor-lo->y*factor;
    auto height=[&](int j){return (pts[j].y*factor-lo->y*factor)/span;};
    std::array<std::array<Segment,4>,2> segments;
    for(int side=0;side<2;++side) {
        int sign=side?-toward:toward;
        for(int k=0;k<4;++k) {
            int j=i+sign*k,end=j+sign;
            segments[side][k]=j<0||j>=255||end<0||end>=255?Segment{0.,1.}:
                Segment{height(end)-height(j),std::abs(pts[end].x-pts[j].x)};
        }
    }
    auto p=segments[0][0],q=segments[1][0];
    double w=std::max(p.width,q.width);
    auto steep=p.rise*(q.width/w)>=q.rise*(p.width/w)?p:q;
    std::array<double,16> result{};
    int pos=0;
    for(int model=0;model<3;++model) for(int depth=model==2?2:1;depth<=3;++depth) {
        for(const auto& flank:segments) {
            double agreement=1.;
            for(int j=1;j<=depth;++j) {
                auto ref=model==1?steep:model==2?flank[j-1]:flank[0];
                agreement=std::min(agreement,slope_match(ref,flank[j]));
            }
            result[pos++]=agreement;
        }
    }
    return result;
}

template<class F> unsigned char pay_case(F objective,Bytes& ledger) {
    observed::State state(-16.,16.,256);
    int calls=0;
    auto pay=[&](double x){++calls;return objective(x);};
    state.scout(pay);
    for(int j=0;j<44;++j) state.step(pay,false);
    int k=state.cutoff();
    observed::LastChoice choice{};
    double prefix_best=INFINITY;
    for(int j=0;j<4;++j) {
        if(j==4-k) state.reopen(false);
        if(j==3) {choice=state.choice();prefix_best=state.best;}
        state.step(pay,j>=4-k);
    }
    require(state.calls==256,"logical budget");
    auto native=state.history[255];
    bool distinct=std::isfinite(choice.v)&&choice.v!=native.x;
    Point v=distinct?Point{choice.v,pay(choice.v)}:native;
    require(calls==256+int(distinct),"shared physical budget");
    size_t start=ledger.size();
    for(int j=0;j<256;++j) observation(ledger,state.history[j]);
    observation(ledger,v);
    bool check=!choice.height&&choice.count>=3,reopened=false,veto=false,keep=false;
    std::array<double,4> cf{};
    std::array<double,6> vf{};
    std::array<double,16> bf{};
    if(check) {
        cf=local_features(ledger.data()+start,false,32./207.);
        reopened=cf[3]>=64.;
    }
    if(reopened&&distinct) {
        vf=veto_features(ledger.data()+start,false,native.x,v.x);
        veto=vf[2]>=.5&&vf[4]>=.375;
    }
    if(veto) {
        bf=bilateral_features(state.history.data(),v.x);
        double a=bf[toward_index],b=bf[away_index];
        if(sorted_thresholds&&a>b) std::swap(a,b);
        keep=a>=weak_threshold&&b>=strong_threshold;
    }
    int parent_cat=category(std::max(0.,state.best+1.));
    int v_cat=category(std::max(0.,std::min(prefix_best,v.y)+1.));
    unsigned char code=parent_cat|(v_cat<<2)|(distinct<<4)|((choice.height||reopened)<<5)|(veto<<6)|(keep<<7);
    unsigned char details[]={code,static_cast<unsigned char>(k),choice.count,static_cast<unsigned char>(choice.height),
                             static_cast<unsigned char>(check),static_cast<unsigned char>(reopened)};
    append(ledger,details,sizeof(details));
    if(check) for(double value:cf) write_double(ledger,value);
    if(reopened&&distinct) for(double value:vf) write_double(ledger,value);
    if(veto) for(double value:bf) write_double(ledger,value);
    return code;
}

struct Center { std::array<unsigned char,6> codes; Digest digest; };

void header(Bytes& bytes,const char* tag,const std::string& panel,uint64_t first) {
    append(bytes,tag,std::char_traits<char>::length(tag)+1);
    append(bytes,selected_hash,sizeof(selected_hash));
    append(bytes,panel.c_str(),panel.size()+1);
    append(bytes,&first,sizeof(first));
}

Center measure_center(const std::string& panel,uint64_t index,const Params& params) {
    Center result{};
    Bytes ledger;
    ledger.reserve(26000);
    header(ledger,"spiral-opt/bilateral/center/v1",panel,index);
    append(ledger,params.data(),sizeof(params));
    int cell=0;
    for(int family=0;family<3;++family) for(double width:{.015,.06}) {
        if(family==2) result.codes[cell++]=pay_case(Objective{params,3,width},ledger);
        else result.codes[cell++]=pay_case([&](double x){
            double u=(x-params[0])/width,t=(x-params[2])/params[3];
            return std::min({1.-std::exp(-x*x),std::pow(t,2.)-.4,(family==0?std::abs(u):u*u)-1.});
        },ledger);
    }
    SHA256(ledger.data(),ledger.size(),result.digest.data());
    return result;
}

int main(int argc,char** argv) {
    try {
        require(argc==7,"measure PANEL PARAMS OUT FIRST COUNT WORKERS");
        std::string panel=argv[1],output=argv[3],tmp=output+".pending";
        require(panel=="confirm-a"||panel=="confirm-b","unknown panel");
        int64_t first=std::stoll(argv[4]),count=std::stoll(argv[5]);
        int workers=std::stoi(argv[6]);
        require(first>=0&&count>0&&first%64==0&&count%64==0&&workers>0,"invalid groups or worker count");
        std::ifstream input(argv[2],std::ios::binary);
        input.seekg(first*sizeof(Params));
        std::ofstream file(tmp,std::ios::binary);
        require(input.good()&&file.good(),"open files");
        omp_set_num_threads(workers);
        for(int64_t start=0;start<count;start+=1024) {
            int n=static_cast<int>(std::min<int64_t>(1024,count-start));
            std::vector<Params> params(n);
            input.read(reinterpret_cast<char*>(params.data()),n*sizeof(Params));
            require(input.good(),"missing input");
            std::vector<Center> rows(n);
            #pragma omp parallel for schedule(static)
            for(int i=0;i<n;++i) rows[i]=measure_center(panel,first+start+i,params[i]);
            for(int group=0;group<n;group+=64) {
                Bytes hashes;
                header(hashes,"spiral-opt/bilateral/group/v1",panel,first+start+group);
                for(int j=group;j<group+64;++j) {
                    file.write(reinterpret_cast<const char*>(rows[j].codes.data()),rows[j].codes.size());
                    append(hashes,rows[j].digest.data(),rows[j].digest.size());
                }
                Digest digest;
                SHA256(hashes.data(),hashes.size(),digest.data());
                file.write(reinterpret_cast<const char*>(digest.data()),digest.size());
            }
        }
        file.close();
        require(!file.fail(),"write failed");
        std::filesystem::rename(tmp,output);
    } catch(const std::exception& ex) {std::cerr<<ex.what()<<"\n";return 1;}
}
