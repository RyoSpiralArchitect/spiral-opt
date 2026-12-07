// Measure the common prefix and both terminal offers using the published native solver.
#include "inherited.hpp"
#include <stdexcept>

constexpr int slots=60, group=256, metrics=10;
struct Cell {int phase, family; double width, depth; bool deformed;};
const auto cells=[] {
    std::array<Cell,slots> result{};
    int k=0;
    for(int phase:{2,4,5,6}) for(int family=0;family<3;++family)
        for(double width:{.015,.06,.0125,.0225}) result[k++]={phase,family,width,.4,false};
    for(bool changed:{false,true}) for(int family=0;family<3;++family)
        for(double width:{.0125,.0225}) result[k++]={5,family,width,.25,changed};
    return result;
}();
constexpr char center_tag[]="spiral-opt/flank-reopen/center/v1";
constexpr char group_tag[]="spiral-opt/flank-reopen/group/v1";

struct Query {uint32_t center; uint8_t slot, code, flags, pad;};
struct Sparse {uint32_t center; uint8_t slot, code, status, pad; uint32_t bits;};
struct Diagnostic {Query key; std::array<double,6> spans;};
static_assert(sizeof(Query)==8 && sizeof(Sparse)==12 && sizeof(Diagnostic)==56);
static_assert(std::endian::native==std::endian::little);

uint32_t evidence(const Result& r,const Bytes& paid) {
    uint32_t bits=1;  // Unconditional reopening.
    auto features=describe(0,0,r,paid);
    if(!features) return bits;
    const auto& f=features->data;
    const auto wing=shoulder_errors(paid,f[6]);
    constexpr double tolerances[]={0x1p-46,0x1p-36,0x1p-26};
    for(int k=0;k<3;++k) {
        double tol=tolerances[k];
        bool basin=f[4]!=-9. && std::abs(f[4]-basin_calibration)<=tol;
        bool left=wing[k]<=tol, right=wing[k+6]<=tol;
        bool one=left||right;
        std::array<bool,6> ok{f[3]<=tol,basin,one,left&&right,basin||one,basin&&one};
        for(int j=0;j<6;++j) if(ok[j]) bits|=uint32_t(1)<<(1+3*j+k);
    }
    return bits;
}

bool closed(const Result& r) {return (r.code&240)==112 && r.flags==0;}
bool valid_status(unsigned char status) {return status==0 || status==1 || status==2 || status==4;}

struct CenterRecord {
    Digest digest{};
    std::array<uint16_t,slots> metrics_bits{};
    std::vector<Sparse> rows;
    std::vector<Diagnostic> diagnostics;
};

CenterRecord measure_center(const Params& p,uint32_t center) {
    CenterRecord result;
    Bytes commitment,paid;
    commitment.reserve(slots*4200);paid.reserve(4450);
    append(commitment,center_tag,sizeof(center_tag));append(commitment,p.data(),sizeof(p));
    for(uint8_t slot=0;slot<slots;++slot) {
        const auto& c=cells[slot];
        auto r=evaluate(p,center,c.phase,2*c.family,paid,c.width,c.depth,c.deformed);
        bool shut=closed(r);
        uint32_t bits=(shut || (r.flags&2))?evidence(r,paid):0;
        bool exterior=r.flags&1;
        bool pv=exterior || ((r.flags&2) && (bits&(1u<<13)));
        auto native=r.code&3,v=(r.code>>2)&3;
        int incumbent=pv?v:native,old=exterior?v:native,curvature=(r.code&32)?v:native;
        uint8_t status=shut?r.status:255;
        std::array<bool,metrics> counts{bool(r.code&16),incumbent==2,incumbent>=1,
            curvature==2&&incumbent<2,curvature>=1&&incumbent<1,
            incumbent==2&&old<2,incumbent>=1&&old<1,shut,bool(r.flags&2),pv};
        for(int j=0;j<metrics;++j) if(counts[j]) result.metrics_bits[slot]|=uint16_t(1u<<j);
        uint8_t decision[]{slot,r.code,r.flags,status,static_cast<uint8_t>(pv)};
        append(commitment,decision,sizeof decision);
        append(commitment,&bits,sizeof bits);
        append(commitment,paid.data(),257*16);
        if(shut) {
            require(valid_status(status),"unexpected closed status");
            result.rows.push_back({center,slot,r.code,status,0,bits});
            append(commitment,r.geometry.data(),sizeof(r.geometry));
            if(native!=v) result.diagnostics.push_back({{center,slot,r.code,status,0},r.geometry});
        }
    }
    SHA256(commitment.data(),commitment.size(),result.digest.data());
    return result;
}

template<class T> void put(std::ofstream& f,const T& v) {f.write(reinterpret_cast<const char*>(&v),sizeof(v));}
template<class T> void put_all(std::ofstream& f,const std::vector<T>& v) {
    if(!v.empty()) f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T));
}

void historical(const char* parameters,const char* queries,const std::string& out) {
    std::ifstream params(parameters,std::ios::binary),input(queries,std::ios::binary);
    require(params.good() && input.good() && fs::file_size(queries)%sizeof(Query)==0,"historical inputs");
    std::ofstream rows(out+".rows.pending",std::ios::binary),diag(out+".geometry.pending",std::ios::binary);
    std::vector<Query> batch(2048);
    while(input.read(reinterpret_cast<char*>(batch.data()),batch.size()*sizeof(Query)) || input.gcount()) {
        int n=input.gcount()/sizeof(Query);
        std::vector<Params> p(n);std::vector<Sparse> built(n);std::vector<Diagnostic> details(n);
        for(int j=0;j<n;++j) {
            params.seekg(uint64_t(batch[j].center)*sizeof(Params));
            params.read(reinterpret_cast<char*>(p[j].data()),sizeof(Params));require(params.good(),"old parameter index");
        }
        #pragma omp parallel for schedule(static)
        for(int j=0;j<n;++j) {
            const auto& q=batch[j];const auto& c=cells.at(q.slot);Bytes paid;
            auto r=evaluate(p[j],q.center,c.phase,2*c.family,paid,c.width,c.depth,c.deformed);
            require(q.pad==0 && q.code==r.code && q.flags==r.flags && closed(r) && valid_status(r.status),"historical endpoint or gate mismatch");
            built[j]={q.center,q.slot,r.code,r.status,0,evidence(r,paid)};
            details[j]={{q.center,q.slot,r.code,r.status,0},r.geometry};
        }
        put_all(rows,built);
        for(int j=0;j<n;++j) if((built[j].code&3)!=((built[j].code>>2)&3)) put(diag,details[j]);
    }
    rows.close();diag.close();require(rows.good() && diag.good(),"historical write");
    fs::rename(out+".rows.pending",out+".rows");fs::rename(out+".geometry.pending",out+".geometry");
}

void fresh(const std::string& panel,const char* param_path,const std::string& out,uint32_t first,uint32_t count) {
    require(count && count%group==0 && first%group==0 && (uint64_t(first)+count)*sizeof(Params)<=fs::file_size(param_path),"fresh range");
    std::ifstream params(param_path,std::ios::binary);
    params.seekg(uint64_t(first)*sizeof(Params));
    std::ofstream groups(out+".groups.pending",std::ios::binary),rows(out+".rows.pending",std::ios::binary),diag(out+".geometry.pending",std::ios::binary);
    std::array<Params,group> p;
    for(uint32_t start=first; start<first+count; start+=group) {
        params.read(reinterpret_cast<char*>(p.data()),sizeof(p));require(params.good(),"fresh parameters");
        std::array<CenterRecord,group> items;
        #pragma omp parallel for schedule(static)
        for(int k=0;k<group;++k) items[k]=measure_center(p[k],start+k);
        std::array<std::array<uint16_t,metrics>,slots> counts{};
        Bytes hashes;append(hashes,group_tag,sizeof(group_tag));append(hashes,panel.c_str(),panel.size()+1);
        uint64_t index=start;append(hashes,&index,sizeof(index));
        for(const auto& item:items) {
            append(hashes,item.digest.data(),item.digest.size());
            for(int s=0;s<slots;++s) for(int j=0;j<metrics;++j) counts[s][j]+=(item.metrics_bits[s]>>j)&1;
            put_all(rows,item.rows);put_all(diag,item.diagnostics);
        }
        Digest digest;SHA256(hashes.data(),hashes.size(),digest.data());
        put(groups,digest);put(groups,counts);
    }
    groups.close();rows.close();diag.close();require(groups.good() && rows.good() && diag.good(),"fresh write");
    for(const char* ext:{".groups",".rows",".geometry"}) fs::rename(out+ext+".pending",out+ext);
}

int main(int argc,char** argv) {
    try {
        int threads=argc>1?std::stoi(argv[argc-1]):0;
        require(threads>0,"positive worker count required");omp_set_num_threads(threads);
        if(argc==6 && std::string(argv[1])=="history") historical(argv[2],argv[3],argv[4]);
        else if(argc==8 && std::string(argv[1])=="fresh") fresh(argv[2],argv[3],argv[4],std::stoul(argv[5]),std::stoul(argv[6]));
        else throw std::invalid_argument("history PARAMS QUERIES OUT THREADS or fresh PANEL PARAMS OUT FIRST COUNT THREADS");
    } catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
}
