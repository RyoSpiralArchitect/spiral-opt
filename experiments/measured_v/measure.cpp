
namespace measured_v {
constexpr char center_tag[]="spiral-opt/measured-v/center/v1";
constexpr char group_tag[]="spiral-opt/measured-v/group/v1";
Point at(const Bytes& paid, int i) {
    return {read_double(paid.data()+16*i),read_double(paid.data()+16*i+8)};
}
struct Neighbors {
    std::array<Point,3> p{};
    int count=0;
    void add(Point other, bool left) {
        auto nearer=[left](Point a,Point b){return left ? a.x>b.x : a.x<b.x;};
        if (count==3 && !nearer(other,p[2])) return;
        int j=std::min(count,2);
        while (j>0 && nearer(other,p[j-1])) { p[j]=p[j-1]; --j; }
        p[j]=other;
        count=std::min(count+1,3);
    }
};
struct Offer { Point bottom{}; double v=0, steep=0, drop=0, pred=0; unsigned mask=0, distance=0, balance=0; };
Offer probe(const Bytes& paid, Point best, double high, double planned) {
    // The 208-point paid scout is already sorted. Merge only the nearer refinement points.
    int begin=0,end=208;
    while(begin<end) {
        int mid=(begin+end)/2;
        if(read_double(paid.data()+16*mid)<best.x) begin=mid+1; else end=mid;
    }
    Neighbors l,r;
    for(int i=std::max(0,begin-3);i<std::min(208,begin+4);++i) {
        Point p=at(paid,i);
        if(p.x<best.x) l.add(p,true);
        if(p.x>best.x) r.add(p,false);
    }
    for(int i=208;i<254;++i) {
        Point p=at(paid,i);
        if(p.x<best.x) l.add(p,true);
        if(p.x>best.x) r.add(p,false);
    }
    if(l.count<3 || r.count<3) return {};
    Point a=l.p[0],b=best,c=r.p[0];
    double scale=std::isfinite(high-b.y)?1.:.5, span=high*scale-b.y*scale;
    double dl=b.x-a.x, dr=c.x-b.x, w=c.x-a.x;
    if(!(span>0 && b.y<std::min(a.y,c.y) && std::isfinite(w))) return {};
    double hl=(a.y*scale-b.y*scale)/span,hr=(c.y*scale-b.y*scale)/span;
    double sl=hl*(dr/w),sr=hr*(dl/w);
    if(!(std::max(sl,sr)>0)) return {};
    bool left=sl>=sr;
    double v=left?b.x+.5*dr*(1.-sr/sl):b.x-.5*dl*(1.-sl/sr);
    if(!(a.x<v && v<c.x && v!=b.x && v!=planned)) return {};
    double ml=(a.y-b.y)/dl,mr=(c.y-b.y)/dr,steep=std::max(ml,mr);
    double drop=steep*std::abs(v-b.x),pred=b.y-drop;
    if(!(steep>0 && drop>0 && std::isfinite(ml) && std::isfinite(mr) && std::isfinite(drop) && std::isfinite(pred))) return {};
    bool lf=l.p[1].y==l.p[2].y && l.p[1].y>b.y,rf=r.p[1].y==r.p[2].y && r.p[1].y>b.y;
    auto& side=left?l:r;
    double outer=(side.p[1].y-side.p[0].y)/std::abs(side.p[1].x-side.p[0].x);
    double error=std::abs(outer/steep-1.);
    bool tight=error<=0x1p-30,loose=error<=0x1p-10,both=lf&&rf,equal=both && l.p[1].y==r.p[1].y;
    unsigned mask=1u | unsigned(lf||rf)<<1 | unsigned(both)<<2 | unsigned(equal)<<3 |
                  unsigned(loose)<<4 | unsigned(tight)<<5 | unsigned(tight && (left?rf:lf))<<6;
    bool outside=planned<=a.x || planned>=c.x;
    double ratio=std::min(ml,mr)/steep;
    return {b,v,steep,drop,pred,mask,unsigned(outside)+unsigned(outside && std::abs(planned-b.x)>=32./207.),
            unsigned(ratio<=.25)+unsigned(ratio<=.0625)};
}
struct Adjust {unsigned window=4; double half,full; bool half_ok=false,full_ok=false;};
Adjust update(const Offer& g,double measured,double planned) {
    double response=(measured-g.pred)/g.drop, floor=.5*g.pred+.5*measured;
    double x=g.bottom.x+(g.v>g.bottom.x?1.:-1.)*((g.bottom.y-floor)/g.steep);
    double lo=std::min(g.bottom.x,g.v),hi=std::max(g.bottom.x,g.v);
    Adjust a{4,planned,planned};
    if(!(0<response && response<=2 && floor<std::min(measured,g.bottom.y) && lo<x && x<hi)) return a;
    a.window=unsigned(response>.0625)+unsigned(response>.5)+unsigned(response>1.);
    double half=g.v+.5*(x-g.v);
    if(lo<half && half<hi && half!=planned) {a.half=half;a.half_ok=true;}
    if(x!=planned) {a.full=x;a.full_ok=true;}
    return a;
}
struct Count {uint32_t old_distinct=0,old_extra=0,probe_extra=0;};
struct Measured {uint32_t word; Count count;};
Measured measure(const Params& p,uint32_t id,uint8_t slot,Bytes& paid,Bytes& trace) {
    const auto& cell=fresh_cells[slot];
    ResultCase old=compare(p,id,slot,cell,paid,&trace);
    Point best=at(paid,0);double high=best.y;
    for(int i=1;i<254;++i) {
        Point q=at(paid,i);
        if(q.y<best.y || (q.y==best.y && q.x<best.x)) best=q;
        high=std::max(high,q.y);
    }
    Point plan=at(paid,254),native=at(paid,255),v256=at(paid,256);
    uint32_t p254=grade(best.y),p255=grade(std::min(best.y,plan.y)),parent=old.row.parent;
    uint32_t legacy=(old.source&32)?old.row.vertex:parent,anchor=parent;
    const auto& f=old.guard;const auto& model=old.row.models[0];
    if(old.eligible && f[0]>=0 && f[0]<=0x1p-14 && f[3]>=8. && f[3]<8.5 && model.window<=4 && (model.actions&1)) anchor=model.categories&3;
    Offer g=probe(paid,best,high,plan.x);
    std::array<Point,3> extra{};int n=0;
    auto pay=[&](double x) {
        for(Point q:{plan,native,v256}) if(x==q.x) return q.y;
        for(int j=0;j<n;++j) if(x==extra[j].x) return extra[j].y;
        require(n<3,"extra endpoint count");
        double y=value(p,cell,x);
        extra[n++]={x,y};
        return y;
    };
    uint32_t early=p254,half=parent,full=parent;
    Adjust a{4,plan.x,plan.x};
    if(g.mask) {
        double y=pay(g.v);
        early=grade(std::min(best.y,y));
        a=update(g,y,plan.x);
        half=grade(std::min({best.y,y,pay(a.half)}));
        full=grade(std::min({best.y,y,pay(a.full)}));
        for(double z:{best.x,best.y,g.v,g.steep,g.drop,g.pred,y,a.half,a.full}) append_val(trace,z);
    }
    uint32_t word=p254 | (p255<<2) | (parent<<4) | (early<<6) | (legacy<<8) | (half<<10) | (full<<12) |
        (anchor<<14) | (g.mask<<16) | (g.distance<<23) | (g.balance<<25) | (a.window<<27) |
        (uint32_t(a.half_ok)<<30) | (uint32_t(a.full_ok)<<31);
    append_val(trace,word);append_val(trace,uint8_t(n));
    for(int j=0;j<n;++j) {append_val(trace,extra[j].x);append_val(trace,extra[j].y);}
    return {word,{old.counts[5],old.counts[6],static_cast<uint32_t>(n)}};
}
using Codes=std::array<uint32_t,slots>;
struct Center { Digest digest; Codes words; Count count{}; };
void add(Count& a,Count b) {a.old_distinct+=b.old_distinct;a.old_extra+=b.old_extra;a.probe_extra+=b.probe_extra;}
Center center(const Params& p,uint32_t id) {
    Center out;Bytes paid,trace;paid.reserve(4600);trace.reserve(slots*4500);
    append(trace,center_tag,sizeof(center_tag));append(trace,p.data(),sizeof(p));
    for(uint8_t s=0;s<slots;++s) {
        auto res=measure(p,id,s,paid,trace);
        out.words[s]=res.word;add(out.count,res.count);
    }
    SHA256(trace.data(),trace.size(),out.digest.data());return out;
}
void panel(const std::string& name,const std::string& params,const std::string& dest,uint32_t count) {
    require(count && count%group_size==0 && fs::file_size(params)>=uint64_t(count)*sizeof(Params),"invalid panel size");
    std::ifstream src(params,std::ios::binary);
    std::ofstream codes(dest+".codes.pending",std::ios::binary),groups(dest+".groups.pending",std::ios::binary);
    for(uint32_t start=0;start<count;start+=group_size) {
        std::array<Params,group_size> inputs;
        src.read(reinterpret_cast<char*>(inputs.data()),sizeof(inputs));require(src.good(),"parameter read");
        std::array<Center,group_size> result;
        #pragma omp parallel for schedule(static)
        for(int j=0;j<group_size;++j) result[j]=center(inputs[j],start+j);
        Bytes trace;append(trace,group_tag,sizeof(group_tag));append(trace,name.c_str(),name.size()+1);
        append_val(trace,uint64_t(start));Count calls{};
        for(const auto& item:result) {append(trace,item.digest.data(),32);put(codes,item.words);add(calls,item.count);}
        Digest dg;SHA256(trace.data(),trace.size(),dg.data());put(groups,dg);put(groups,calls);
    }
    groups.close();codes.close();require(groups.good() && codes.good(),"write panel");
    for(const char* ext:{".groups",".codes"}) fs::rename(dest+ext+".pending",dest+ext);
}
void challenge(const std::string& params,const std::string& queries,const std::string& dest) {
    std::ifstream in(params,std::ios::binary),keys(queries,std::ios::binary);
    std::ofstream out(dest+".pending",std::ios::binary); Query q;
    while(keys.read(reinterpret_cast<char*>(&q),sizeof(q))) {
        Params p;in.seekg(uint64_t(q.center)*sizeof(p));in.read(reinterpret_cast<char*>(p.data()),sizeof(p));require(in.good(),"challenge params");
        Bytes paid,trace;auto m=measure(p,q.center,q.slot,paid,trace);
        require(((m.word>>4)&3)==q.code && ((m.word>>8)&3)==q.status,"old challenge grades");
        put(out,q);put(out,m.word);
    }
    require(keys.eof() && !keys.gcount(),"incomplete challenge");out.close();require(out.good(),"write challenge");
    fs::rename(dest+".pending",dest);
}
}
int main(int argc,char** argv) {
    try {
        if(argc==7 && std::string(argv[1])=="panel") {
            int workers=std::stoi(argv[6]);require(workers>0,"positive workers");omp_set_num_threads(workers);
            measured_v::panel(argv[2],argv[3],argv[4],std::stoul(argv[5]));
        } else if(argc==5 && std::string(argv[1])=="challenge") measured_v::challenge(argv[2],argv[3],argv[4]);
        else throw std::invalid_argument("panel NAME PARAMETERS OUTPUT COUNT WORKERS | challenge PARAMETERS QUERIES OUTPUT");
    } catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
}
