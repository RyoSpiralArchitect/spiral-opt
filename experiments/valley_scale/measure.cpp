// The generated header reuses the published 255-point parent and both measured endpoints.
#include "inherited.hpp"
#include <limits>

struct Case { int pi, family; double width, depth; };
constexpr std::array<double,4> widths{.015,.06,.0125,.0225};
const auto cells=[] {
    std::vector<Case> all;
    for(int pi:{2,4,5,6}) for(int family=0;family<3;++family)
        for(double width:widths) all.push_back({pi,family,width,.4});
    for(int family=0;family<3;++family) for(double width:{.0125,.0225})
        all.push_back({5,family,width,.25});
    return all;
}();

struct Row {
    std::uint32_t center;
    unsigned char slot,code,flags,pad;
    std::array<double,12> data;
};
static_assert(sizeof(Row)==104 && offsetof(Row,data)==8);

Row describe(unsigned id, unsigned char slot, const Result& result, const Bytes& paid) {
    std::array<Point,255> pts;
    for(int j=0;j<255;++j) pts[j]={read_double(paid.data()+16*j),read_double(paid.data()+16*j+8)};
    std::sort(pts.begin(),pts.end(),[](Point a,Point b){return a.x<b.x;});
    int i=std::min_element(pts.begin(),pts.end(),[](Point a,Point b){return a.y<b.y;})-pts.begin();
    require(i>=3 && i+3<255,"eligible flank incomplete");
    Point b=pts[i],l=pts[i-1],r=pts[i+1];
    double steep_l=(l.y-b.y)/(b.x-l.x), steep_r=(r.y-b.y)/(r.x-b.x);
    double steep=std::max(steep_l,steep_r);
    double v=read_double(paid.data()+256*16);
    double apex=b.y-steep*std::abs(v-b.x);
    double high=std::max_element(pts.begin(),pts.end(),[](Point a,Point c){return a.y<c.y;})->y;
    double relief=high-apex, cap=INFINITY, fit=0.;
    for(int sign:{-1,1}) {
        double lip=std::max(pts[i+2*sign].y,pts[i+3*sign].y);
        cap=std::min(cap,lip);
        for(int step:{2,3}) {
            auto p=pts[i+step*sign];
            double predicted=std::min(lip,apex+steep*std::abs(p.x-v));
            fit=std::max(fit,std::abs(p.y-predicted)/relief);
        }
    }
    double half=(cap-apex)/steep;
    require(half>0. && relief>0.,"invalid width");
    double alt=INFINITY, mid=INFINITY;
    for(int j=1;j<254;++j) {
        auto p=pts[j];
        if(std::abs(j-i)<4 || !(p.y<std::min(pts[j-1].y,pts[j+1].y))) continue;
        double dl=p.x-pts[j-1].x,dr=pts[j+1].x-p.x;
        double a=(pts[j-1].y-p.y)/dl,c=(pts[j+1].y-p.y)/dr;
        double curvature=(a+c)/(dl+dr), gradient=c-curvature*dr;
        double offset=-.5*gradient/curvature;
        double floor=-dl<offset && offset<dr ? p.y+.5*gradient*offset : p.y;
        alt=std::min(alt,floor);
        mid=std::min(mid,std::abs((high-floor)-(floor-apex))/relief);
    }
    const auto& g=result.slope.geometry;
    return {id,slot,result.code,result.flags,0,{steep,std::min(steep_l,steep_r)/steep,(r.x-l.x)/half,
            fit,alt<high?(apex-alt)/(high-alt):-9.,alt<high?mid:2.,apex,g[1],g[8],g[9],g[10],g[11]}};
}

constexpr char center_tag[]="spiral-opt/valley-scale/center/v1";
constexpr char group_tag[]="spiral-opt/valley-scale/group/v1";
struct Measurement { Bytes codes; std::vector<Row> rows; Digest digest; };

Measurement measure(const Params& p,unsigned id) {
    Measurement m;
    Bytes all,paid;
    all.reserve(cells.size()*4200);paid.reserve(4200);
    append(all,center_tag,sizeof(center_tag));append(all,p.data(),sizeof(p));
    for(unsigned char slot=0;slot<cells.size();++slot) {
        const auto c=cells[slot];
        auto r=evaluate(p,id,c.pi,2*c.family,paid,c.width,c.depth);
        m.codes.push_back(r.code);m.codes.push_back(r.flags);
        all.push_back(slot);all.push_back(r.code);all.push_back(r.flags);
        append(all,paid.data(),257*16);
        if(r.flags&2) {
            auto row=describe(id,slot,r,paid);
            m.rows.push_back(row);append(all,&row,sizeof(row));
        }
    }
    SHA256(all.data(),all.size(),m.digest.data());
    return m;
}

void fresh(std::string panel,std::string params,std::string path,unsigned count) {
    require(count && count%64==0 && fs::file_size(params)>=uint64_t(count)*sizeof(Params),"parameter count");
    std::string tmp=path+"."+std::to_string(getpid());
    std::ifstream input(params,std::ios::binary);
    std::ofstream ledger(tmp+".ledger",std::ios::binary),out(tmp+".features",std::ios::binary);
    for(unsigned first=0;first<count;first+=512) {
        int n=std::min(512u,count-first);
        std::vector<Params> p(n);std::vector<Measurement> m(n);
        input.read(reinterpret_cast<char*>(p.data()),n*sizeof(Params));require(input.good(),"read");
        #pragma omp parallel for schedule(static)
        for(int j=0;j<n;++j) m[j]=measure(p[j],first+j);
        for(int j=0;j<n;j+=64) {
            Bytes hashes;
            append(hashes,group_tag,sizeof(group_tag));append(hashes,panel.c_str(),panel.size()+1);
            uint64_t index=first+j;append(hashes,&index,sizeof(index));
            for(int k=j;k<j+64;++k) {
                auto& c=m[k];
                ledger.write(reinterpret_cast<char*>(c.codes.data()),c.codes.size());
                if(!c.rows.empty()) out.write(reinterpret_cast<char*>(c.rows.data()),c.rows.size()*sizeof(Row));
                append(hashes,c.digest.data(),c.digest.size());
            }
            Digest h;SHA256(hashes.data(),hashes.size(),h.data());
            ledger.write(reinterpret_cast<char*>(h.data()),h.size());
        }
    }
    ledger.close();out.close();require(ledger.good() && out.good(),"write fresh");
    fs::rename(tmp+".features",path+".features");fs::rename(tmp+".ledger",path+".ledger");
}

void development(std::string params,std::string previous,std::string path) {
    std::ifstream input(params,std::ios::binary),old(previous,std::ios::binary);
    require(input.good() && old.good() && fs::file_size(previous)%sizeof(Slope)==0,"old inputs");
    auto tmp=path+".pending";
    std::ofstream output(tmp,std::ios::binary);
    std::vector<Slope> block(2048);
    while(old.read(reinterpret_cast<char*>(block.data()),block.size()*sizeof(Slope)) || old.gcount()) {
        int n=old.gcount()/sizeof(Slope);
        std::vector<Params> p(n);std::vector<Row> rows(n);
        for(int j=0;j<n;++j) {
            input.seekg(uint64_t(block[j].center)*sizeof(Params));
            input.read(reinterpret_cast<char*>(p[j].data()),sizeof(Params));require(input.good(),"old parameters");
        }
        #pragma omp parallel for schedule(static)
        for(int j=0;j<n;++j) {
            auto& s=block[j];Bytes record;
            auto r=evaluate(p[j],s.center,s.phase,s.cell,record,s.cell%2?.06:.015,.4);
            require(std::memcmp(&r.slope,&s,sizeof(Slope))==0,"old paid geometry or decision mismatch");
            rows[j]=describe(s.center,s.phase*6+s.cell,r,record);
        }
        output.write(reinterpret_cast<char*>(rows.data()),n*sizeof(Row));
    }
    output.close();require(output.good(),"write development");fs::rename(tmp,path);
}

int main(int argc,char** argv) {
    try {
        require(argc>=6,"dev PARAMS PREVIOUS_SLOPES OUTPUT WORKERS | fresh PANEL PARAMS OUTPUT COUNT WORKERS");
        int threads=std::stoi(argv[argc-1]);require(threads>0,"workers");omp_set_num_threads(threads);
        if(std::string(argv[1])=="dev" && argc==6) development(argv[2],argv[3],argv[4]);
        else if(std::string(argv[1])=="fresh" && argc==7) fresh(argv[2],argv[3],argv[4],std::stoul(argv[5]));
        else throw std::invalid_argument("mode or arity");
    } catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
    return 0;
}
