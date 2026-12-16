
// Seven per-slot counters in each group and a sparse row for every actionable response.
struct Row {
    uint32_t center;
    uint8_t slot, parent, vertex, flags;
    double response, predicted, drop, parent_gap, vertex_gap;
};
static_assert(sizeof(Row) == 48);

using Counts = std::array<uint16_t,7>;
using Total = std::array<Counts,slots>;
struct Case {
    Counts counts{};
    std::optional<Row> row;
    double contrast = -1.;
};

struct Depth {
    uint8_t flags;
    double contrast;
};

Depth depth(const Bytes& paid, const Offer& g, double high) {
    std::array<Point,254> xs;
    for (int j=0; j<254; ++j) xs[j] = at(paid,j);
    std::sort(xs.begin(),xs.end(),[](Point a, Point b){return a.x < b.x;});
    int i=0;
    while (i<254 && xs[i].x!=g.bottom.x) ++i;
    require(i>=3 && i+3<254,"incomplete coincident bracket");
    double other=INFINITY;
    for (int j=0; j<254; ++j) if (std::abs(i-j)>1) other=std::min(other,xs[j].y);
    double z = high>other ? (other-g.bottom.y)/(high-other) : -1.;
    uint8_t flags=1;
    if (g.mask & 8) {
        flags |= 2;
        int side = xs[i].x-xs[i-1].x >= xs[i+1].x-xs[i].x ? -1 : 1;
        auto flat = [&](int sign) {
            return i+5*sign>=0 && i+5*sign<254 && xs[i+4*sign].y==xs[i-2].y && xs[i+5*sign].y==xs[i-2].y;
        };
        if (flat(side)) {
            flags |= 4;
            if (flat(-side)) flags |= 8;
        }
    }
    return {flags, std::isfinite(z) ? z : -1.};
}

Case describe_case(const Params& p,uint32_t id,uint8_t slot,Bytes& paid,Bytes& trace) {
    const auto offset=trace.size();
    auto old=compare(p,id,slot,fresh_cells[slot],paid,&trace);
    const auto pc=old.row.parent, vc=old.row.vertex;
    const bool curved=old.source & 32;
    const bool parent_v=trace[offset+5]!=0;
    Point native=at(paid,255), vertex=at(paid,256);
    Case out;
    out.counts[pc]=1;
    out.counts[4]=curved && pc<2 && vc>=2;
    out.counts[6]=native.x!=vertex.x;
    if (curved && !parent_v && native.x!=vertex.x) {
        Point observed=at(paid,254),best=at(paid,0);
        double high=best.y;
        for (int j=1;j<254;++j) {
            Point q=at(paid,j);
            if (q.y<best.y || (q.y==best.y && q.x<best.x)) best=q;
            high=std::max(high,q.y);
        }
        if (observed.y<best.y) {
            auto g=probe(paid,best,high,NAN);
            if (g.mask && g.v==observed.x && observed.y<g.pred) {
                double response=(observed.y-g.pred)/g.drop;
                if (std::isfinite(response) && response<0) {
                    const auto shape=depth(paid,g,high);
                    out.row=Row{id,slot,pc,vc,shape.flags,response,g.pred,g.drop,
                                std::min(observed.y,native.y)+landscape.depth,
                                std::min(observed.y,vertex.y)+landscape.depth};
                    out.contrast=shape.contrast;
                    out.counts[5]=1;
                }
            }
        }
    }
    append_val(trace,uint8_t(curved));
    append_val(trace,uint8_t(out.row.has_value()));
    if (out.row) {
        append_val(trace,*out.row);
        append_val(trace,out.contrast);
    }
    return out;
}

constexpr char center_id[]="spiral-opt/turnback-v/center/v1";
constexpr char group_id[]="spiral-opt/turnback-v/group/v1";
struct Detail {Row row; double contrast;};
static_assert(sizeof(Detail)==56);
struct Center {
    Digest digest;
    Total counts{};
    std::vector<Detail> rows;
};

Center solve(const Params& p,uint32_t id) {
    Center out;
    Bytes paid,trace;
    paid.reserve(4500);
    trace.reserve(slots*4250);
    append(trace,center_id,sizeof(center_id));
    append(trace,p.data(),sizeof(p));
    for (uint8_t s=0;s<slots;++s) {
        auto result=describe_case(p,id,s,paid,trace);
        out.counts[s]=result.counts;
        if (result.row) out.rows.push_back({*result.row,result.contrast});
    }
    SHA256(trace.data(),trace.size(),out.digest.data());
    return out;
}

void panel(const std::string& name,const std::string& params,const std::string& out,uint32_t n) {
    require(n && n%group_size==0 && fs::file_size(params)>=uint64_t(n)*sizeof(Params),"bad panel size");
    std::ifstream input(params,std::ios::binary);
    std::ofstream groups(out+".groups.pending",std::ios::binary),rows(out+".rows.pending",std::ios::binary);
    for (uint32_t start=0;start<n;start+=group_size) {
        std::array<Params,group_size> inputs;
        input.read(reinterpret_cast<char*>(inputs.data()),sizeof(inputs));
        require(input.good(),"parameter read");
        std::array<Center,group_size> results;
        #pragma omp parallel for schedule(static)
        for (int j=0;j<group_size;++j) results[j]=solve(inputs[j],start+j);
        Total total{};
        Bytes bytes;
        append(bytes,group_id,sizeof(group_id));
        append(bytes,name.c_str(),name.size()+1);
        append_val(bytes,uint64_t(start));
        for (const auto& result:results) {
            append(bytes,result.digest.data(),result.digest.size());
            for (int s=0;s<slots;++s)
                for (int k=0;k<7;++k) total[s][k]+=result.counts[s][k];
            for (const auto& detail:result.rows) put(rows,detail);
        }
        Digest digest;
        SHA256(bytes.data(),bytes.size(),digest.data());
        put(groups,digest);
        put(groups,total);
    }
    groups.close();
    rows.close();
    require(groups.good() && rows.good(),"ledger write");
    for (const char* suffix:{".rows",".groups"}) fs::rename(out+suffix+".pending",out+suffix);
}
}

int main(int argc,char** argv) {
    try {
        require(argc==6,"expected PANEL PARAMS OUTPUT CENTERS WORKERS");
        int workers=std::stoi(argv[5]);
        require(workers>0,"positive worker count required");
        omp_set_num_threads(workers);
        turnback::panel(argv[1],argv[2],argv[3],std::stoul(argv[4]));
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
