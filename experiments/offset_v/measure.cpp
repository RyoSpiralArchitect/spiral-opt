// Slots 0:54 retain the original identifiers. Stress slots have trace identifiers 54:72.
Cell study_cell(int s) {
    if (s<54) return fresh_cells[s];
    int k=s-54;
    int regime=k<6 ? 0 : (k<12 ? 2 : 3);
    return Cell{5,(k%6)/2,k%2 ? .021 : .014,.4,false,regime};
}
// BEGIN STUDY
namespace offset_v {
struct Row {
    uint32_t center;
    uint8_t slot, parent, vertex, improved;
    double distance,error,local,raw,scaled,parent_gap,vertex_gap;
};
static_assert(sizeof(Row)==64);
using turnback::at;

bool retained(const turnback::Case& c) {
    if (!c.row) return false;
    double r=c.row->response;
    return -1./6.<=r && r<=-1./6.+14./8192. && std::abs(c.contrast-(1./6.+1./128.))<=6./1024.;
}

// Only observations available before call 256 are read here.
bool features(const Bytes& paid,Row& row) {
    Point x=at(paid,254),best=at(paid,0);
    double high=best.y;
    for (int j=1;j<254;++j) {
        Point q=at(paid,j);
        if (q.y<best.y || (q.y==best.y && q.x<best.x)) best=q;
        high=std::max(high,q.y);
    }
    auto g=turnback::probe(paid,best,high,NAN);
    if (!g.mask || g.v==x.x) return false;
    std::array<Point,255> xs;
    for (int j=0;j<255;++j) xs[j]=at(paid,j);
    std::sort(xs.begin(),xs.end(),[](Point a,Point b){return a.x<b.x;});
    int j=0;
    while (j<255 && xs[j].x!=best.x) ++j;
    require(j>=3 && j+3<255,"no original bracket");
    int dir=x.x>best.x ? 1 : -1;
    if (xs[j+dir].x!=x.x) return false;
    double w=xs[j+(dir>0?2:1)].x-xs[j-(dir<0?2:1)].x;
    row.improved=x.y<best.y;
    int i=(row.improved || (x.y==best.y && x.x<best.x)) ? j+dir : j;
    Point l=xs[i-1],b=xs[i],r=xs[i+1];
    double s=std::max((l.y-b.y)/(b.x-l.x),(r.y-b.y)/(r.x-b.x));
    if (!(s>0. && std::isfinite(s))) return false;
    double alt=INFINITY;
    for (int k=1;k<254;++k) {
        Point p=xs[k];
        if (std::abs(k-i)<4 || !(p.y<xs[k-1].y && p.y<xs[k+1].y)) continue;
        double dl=p.x-xs[k-1].x,dr=xs[k+1].x-p.x;
        double a=(xs[k-1].y-p.y)/dl,c=(xs[k+1].y-p.y)/dr;
        double curvature=(a+c)/(dl+dr),gradient=c-curvature*dr;
        double dx=-.5*gradient/curvature;
        double floor=-dl<dx && dx<dr ? p.y+.5*gradient*dx : p.y;
        alt=std::min(alt,floor);
    }
    double predicted=g.pred+g.steep*std::abs(x.x-g.v);
    row.distance=std::abs(x.x-g.v)/w;
    row.error=std::abs(x.y-predicted)/(high-best.y);
    row.local=std::abs(s/g.steep-1.);
    row.raw=s*32.;
    double top=std::max(x.y,high);
    row.scaled=top>alt ? row.raw/(top-alt) : 0.;
    if (!std::isfinite(row.scaled)) row.scaled=0.;
    return std::isfinite(row.distance) && std::isfinite(row.error) &&
           std::isfinite(row.local) && std::isfinite(row.raw);
}

constexpr char center_id[]="spiral-opt/offset-v/center/v1";
constexpr char group_id[]="spiral-opt/offset-v/group/v1";
using Counts=std::array<uint16_t,8>;
template<int N> struct Center {
    Digest digest,original;
    std::array<Counts,N> counts{};
    std::vector<Row> rows;
};

template<int N> Center<N> solve(const Params& p,uint32_t id) {
    Center<N> out;
    Bytes paid,prior,current;
    paid.reserve(4500);prior.reserve(N*4250);current.reserve(320);
    append(prior,turnback::center_id,sizeof(turnback::center_id));
    append(prior,p.data(),sizeof(p));
    append(current,center_id,sizeof(center_id));
    for (uint8_t s=0;s<N;++s) {
        uint8_t slot=s+(N==54?0:54);
        const auto start=prior.size();
        auto old=turnback::describe_case(p,id,slot,paid,prior);
        const bool curved=prior[start+11+257*16];
        const bool inherited=retained(old);
        uint8_t vc=prior[start+2],pc=inherited?vc:prior[start+1];
        auto& counts=out.counts[s];
        counts[pc]=1;
        counts[4]=curved && pc<2 && vc>=2;
        counts[6]=old.counts[6];
        counts[7]=inherited;
        Row row{};
        bool eligible=curved && !inherited && !prior[start+5] && counts[6] && features(paid,row);
        append_val(current,uint8_t(inherited));
        append_val(current,uint8_t(eligible));
        if (eligible) {
            double best=INFINITY;
            for (int j=0;j<255;++j) best=std::min(best,at(paid,j).y);
            row.center=id;row.slot=s;row.parent=pc;row.vertex=vc;
            row.parent_gap=std::min(best,at(paid,255).y)+landscape.depth;
            row.vertex_gap=std::min(best,at(paid,256).y)+landscape.depth;
            out.rows.push_back(row);
            append_val(current,row);
            counts[5]=1;
        }
    }
    SHA256(prior.data(),prior.size(),out.original.data());
    append(current,out.original.data(),out.original.size());
    SHA256(current.data(),current.size(),out.digest.data());
    return out;
}

void head(Bytes& b,const char* tag,size_t size,const std::string& panel,uint64_t start) {
    append(b,tag,size);append(b,panel.c_str(),panel.size()+1);append_val(b,start);
}

template<int N> void measure(const std::string& name,const std::string& params,const std::string& out,
                            uint32_t n,const std::string& check) {
    require(n && n%group_size==0 && fs::file_size(params)>=uint64_t(n)*sizeof(Params),"bad panel size");
    std::ifstream input(params,std::ios::binary),expected;
    if (!check.empty()) expected.open(check,std::ios::binary);
    std::ofstream groups(out+".groups.pending",std::ios::binary),rows(out+".rows.pending",std::ios::binary);
    for (uint32_t start=0;start<n;start+=group_size) {
        std::array<Params,group_size> inputs;
        input.read(reinterpret_cast<char*>(inputs.data()),sizeof(inputs));
        require(input.good(),"parameter read");
        std::array<Center<N>,group_size> results;
        #pragma omp parallel for schedule(static)
        for (int j=0;j<group_size;++j) results[j]=solve<N>(inputs[j],start+j);
        std::array<Counts,N> total{};
        Bytes bytes,original;
        head(bytes,group_id,sizeof(group_id),name,start);
        head(original,turnback::group_id,sizeof(turnback::group_id),name,start);
        for (const auto& result:results) {
            append(bytes,result.digest.data(),result.digest.size());
            append(original,result.original.data(),result.original.size());
            for (int s=0;s<N;++s)
                for (int k=0;k<8;++k) total[s][k]+=result.counts[s][k];
            for (const auto& row:result.rows) put(rows,row);
        }
        Digest digest;
        if (!check.empty()) {
            Digest prior;
            expected.read(reinterpret_cast<char*>(prior.data()),prior.size());
            expected.ignore(54*7*2);
            SHA256(original.data(),original.size(),digest.data());
            require(expected.good() && digest==prior,"historical trace mismatch");
        }
        SHA256(bytes.data(),bytes.size(),digest.data());
        put(groups,digest);put(groups,total);
    }
    groups.close();rows.close();
    require(groups.good() && rows.good(),"ledger write");
    for (const char* suffix:{".rows",".groups"}) fs::rename(out+suffix+".pending",out+suffix);
}
}

int main(int argc,char** argv) {
    try {
        require(argc==6 || argc==7,"expected PANEL PARAMS OUTPUT CENTERS WORKERS [PRIOR_GROUPS]");
        int workers=std::stoi(argv[5]);require(workers>0,"invalid workers");
        omp_set_num_threads(workers);
        std::string name=argv[1];
        if (name.starts_with("stress-")) offset_v::measure<18>(name,argv[2],argv[3],std::stoul(argv[4]),"");
        else offset_v::measure<54>(name,argv[2],argv[3],std::stoul(argv[4]),argc==7?argv[6]:"");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
