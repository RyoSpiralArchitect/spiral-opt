
#include <stdexcept>
constexpr int slots=54, group_size=256, metrics=7;
struct Cell {int phase,family; double width,competitor; bool central; int regime;};
const auto fresh_cells=[] {
    std::array<Cell,slots> out{};
    int i=0;
    for (int phase:{2,4,5,6}) for (int family=0;family<3;++family)
        for (double w:{.0125,.0225}) out[i++]={phase,family,w,.4,false,0};
    for (int reg=1;reg<=5;++reg) for (int family=0;family<3;++family)
        for (double w:{.0125,.0225}) out[i++]={5,family,w,.4,false,reg};
    return out;
}();
const auto old_cells=[] {
    std::array<Cell,60> out{};
    int i=0;
    for (int phase:{2,4,5,6}) for (int family=0;family<3;++family)
        for (double w:{.015,.06,.0125,.0225}) out[i++]={phase,family,w,.4,false,0};
    for (bool central:{false,true}) for (int family=0;family<3;++family)
        for (double w:{.0125,.0225}) out[i++]={5,family,w,.25,central,0};
    return out;
}();

constexpr char center_tag[]="spiral-opt/background-crossing/center/v1";
constexpr char group_tag[]="spiral-opt/background-crossing/group/v1";
struct Query {uint32_t center; uint8_t slot,code,status,pad;};
struct Model {uint8_t window,actions,categories,pad;};
struct CrossingRow {uint32_t center; uint8_t slot,parent,vertex,pad; std::array<Model,6> models;};
static_assert(sizeof(Query)==8 && sizeof(CrossingRow)==32 && std::endian::native==std::endian::little);
using Counts=std::array<uint16_t,metrics>;
using Totals=std::array<Counts,slots>;
template<class T> void put(std::ofstream& f,const T& t) {f.write(reinterpret_cast<const char*>(&t),sizeof(t));}
template<class T> void append_val(Bytes& b,const T& t) {append(b,&t,sizeof(t));}

uint8_t grade(double y) {
    double gap=y+landscape.depth;
    return (gap<=.01)+(gap<=.001)+(gap<=1e-8);
}
double value(const Params& p,const Cell& c,double x) {
    if (c.regime) return altered_value(p,c.family,c.width,x);
    double u=(x-p[0])/c.width, t=(x-p[2])/p[3];
    double bg=1.-std::exp(-x*x);
    if (c.central && std::abs(x)<1.) {double z=x*x,h=1.-z;bg+=.05*z*z*h*h*h;}
    double well=(c.family==0?std::abs(u):u*u)-1.;
    if (c.family==2) well+=p[4]*std::pow(std::sin(p[5]*u),2.);
    return std::min({bg,std::pow(t,2.)-c.competitor,well});
}

struct ResultCase {CrossingRow row{}; Counts counts{}; GuardFeatures guard{}; bool eligible=false; uint8_t source=0;};
ResultCase compare(const Params& p,uint32_t id,uint8_t slot,const Cell& c,Bytes& paid,Bytes* stream) {
    landscape=shape(p[0],c.regime);
    auto r=evaluate(p,id,c.phase,2*c.family,paid,c.width,c.competitor,c.central);
    bool shut=closed(r);
    uint32_t bits=(shut || (r.flags&2))?evidence(r,paid):0;
    bool pv=(r.flags&1) || ((r.flags&2) && (bits&(1u<<13))) ||
            (shut && (r.status==1 || r.status==2 || r.status==4) && (bits&(1u<<7)));
    bool eligible=shut && r.status==4 && !pv;
    Point native{read_double(paid.data()+255*16),read_double(paid.data()+255*16+8)};
    Point vertex{read_double(paid.data()+256*16),read_double(paid.data()+256*16+8)};
    double best=INFINITY;
    for (int i=0;i<255;++i) best=std::min(best,read_double(paid.data()+i*16+8));
    uint8_t vc=grade(std::min(best,vertex.y)), pc=grade(std::min(best,pv?vertex.y:native.y));
    ResultCase out;
    out.eligible=eligible;out.source=r.code;out.row={id,slot,pc,vc,0,{}};
    if (stream) {
        uint8_t head[]{slot,pc,vc,r.flags,static_cast<uint8_t>(shut?r.status:255),uint8_t(pv),uint8_t(eligible)};
        append(*stream,head,sizeof(head));append_val(*stream,bits);append(*stream,paid.data(),257*16);
    }
    std::vector<Point> extras;
    if (eligible) {
        auto props=projected(paid,native.x,vertex.x);
        for (int i=0;i<6;++i) {
            Model model{props[i].window,0,0,0};
            for (int a=0;a<3;++a) {
                double x=props[i].coordinates[a];
                uint8_t cat=pc;
                if (x!=native.x) {
                    model.actions|=1u<<a;
                    if (x==vertex.x) cat=vc;
                    else {
                        auto it=std::find_if(extras.begin(),extras.end(),[x](Point q){return x==q.x;});
                        if (it==extras.end()) {extras.push_back({x,value(p,c,x)});it=std::prev(extras.end());}
                        cat=grade(std::min(best,it->y));
                    }
                }
                model.categories|=cat<<(2*a);
            }
            out.row.models[i]=model;
        }
        out.guard=guard_features(paid,vertex.x,props[0],r.geometry);
        if (stream) {
            append_val(*stream,out.row);append_val(*stream,out.guard);
            for (const auto& proposal:props) append(*stream,proposal.coordinates.data(),3*sizeof(double));
        }
    }
    if (stream) {
        append_val(*stream,uint8_t(extras.size()));
        for (auto q:extras) {append_val(*stream,q.x);append_val(*stream,q.y);}
    }
    out.counts={uint16_t(pc>=2),uint16_t(pc>=1),uint16_t(pc>=3),uint16_t((r.code&32) && vc>=2 && pc<2),
                uint16_t(eligible),uint16_t(native.x!=vertex.x),uint16_t(extras.size())};
    return out;
}

void history(const char* params,const char* queries,const std::string& out) {
    std::ifstream f(params,std::ios::binary),q(queries,std::ios::binary);
    require(f.good() && q.good() && fs::file_size(queries)%sizeof(Query)==0,"bad historical file");
    std::ofstream target(out+".rows.pending",std::ios::binary),guards(out+".guards.pending",std::ios::binary);
    std::vector<Query> batch(1024);
    while (q.read(reinterpret_cast<char*>(batch.data()),batch.size()*sizeof(Query)) || q.gcount()) {
        int n=q.gcount()/sizeof(Query);
        std::vector<Params> cases(n);std::vector<CrossingRow> rows(n);std::vector<GuardFeatures> features(n);
        for (int i=0;i<n;++i) {
            f.seekg(uint64_t(batch[i].center)*sizeof(Params));
            f.read(reinterpret_cast<char*>(cases[i].data()),sizeof(Params));require(f.good(),"historical parameter read");
        }
        #pragma omp parallel for schedule(static)
        for (int i=0;i<n;++i) {
            const auto& key=batch[i];Bytes paid;
            auto res=compare(cases[i],key.center,key.slot,old_cells.at(key.slot),paid,nullptr);
            require(res.eligible && key.code==res.source && key.status==4 && key.pad==0,"incumbent replay mismatch");
            rows[i]=res.row;features[i]=res.guard;
        }
        guards.write(reinterpret_cast<const char*>(features.data()),features.size()*sizeof(GuardFeatures));
        target.write(reinterpret_cast<const char*>(rows.data()),rows.size()*sizeof(CrossingRow));
    }
    target.close();guards.close();require(target.good() && guards.good(),"historical output");
    for(const char* e:{".rows",".guards"}) fs::rename(out+e+".pending",out+e);
}

struct CenterData {Digest digest{}; Totals totals{}; std::vector<CrossingRow> rows; std::vector<GuardFeatures> guards;};
CenterData center(const Params& p,uint32_t id) {
    Bytes paid,trace;trace.reserve(slots*4300);paid.reserve(4500);
    append(trace,center_tag,sizeof(center_tag));append(trace,p.data(),sizeof(p));
    CenterData out;
    for (uint8_t slot=0;slot<slots;++slot) {
        auto result=compare(p,id,slot,fresh_cells[slot],paid,&trace);
        out.totals[slot]=result.counts;
        if (result.eligible) {out.rows.push_back(result.row);out.guards.push_back(result.guard);}
    }
    SHA256(trace.data(),trace.size(),out.digest.data());
    return out;
}

void fresh(const std::string& panel,const char* params,const std::string& out,uint32_t count) {
    require(count && count%group_size==0 && uint64_t(count)*sizeof(Params)<=fs::file_size(params),"bad fresh range");
    std::ifstream f(params,std::ios::binary);std::ofstream groups(out+".groups.pending",std::ios::binary),rows(out+".rows.pending",std::ios::binary),guards(out+".guards.pending",std::ios::binary);
    std::array<Params,group_size> p;
    for (uint32_t start=0;start<count;start+=group_size) {
        f.read(reinterpret_cast<char*>(p.data()),sizeof(p));require(f.good(),"fresh parameter read");
        std::array<CenterData,group_size> batch;
        #pragma omp parallel for schedule(static)
        for (int k=0;k<group_size;++k) batch[k]=center(p[k],start+k);
        Totals totals{};Bytes hashes;append(hashes,group_tag,sizeof(group_tag));append(hashes,panel.c_str(),panel.size()+1);
        append_val(hashes,uint64_t(start));
        for (const auto& item:batch) {
            append(hashes,item.digest.data(),item.digest.size());
            for (int s=0;s<slots;++s) for(int j=0;j<metrics;++j) totals[s][j]+=item.totals[s][j];
            for(const auto& row:item.rows) put(rows,row);
            for(const auto& g:item.guards) put(guards,g);
        }
        Digest dg;SHA256(hashes.data(),hashes.size(),dg.data());put(groups,dg);put(groups,totals);
    }
    groups.close();rows.close();guards.close();require(groups.good() && rows.good() && guards.good(),"fresh output");
    for (const char* e:{".rows",".groups",".guards"}) fs::rename(out+e+".pending",out+e);
}

int main(int argc,char** argv) {
    try {
        require(argc>=6,"expected history PARAMS QUERIES OUT JOBS or fresh PANEL PARAMS OUT COUNT JOBS");
        auto jobs=std::stoi(argv[argc-1]);require(jobs>0,"positive workers");omp_set_num_threads(jobs);
        if(argc==6 && std::string(argv[1])=="history") history(argv[2],argv[3],argv[4]);
        else if(argc==7 && std::string(argv[1])=="fresh") fresh(argv[2],argv[3],argv[4],std::stoul(argv[5]));
        else throw std::invalid_argument("bad command");
    } catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
}
