
constexpr std::array<double,5> windows{0x1p-12,0x1p-10,0x1p-8,0x1p-6,0x1p-4};
struct Crossing {
    uint8_t window=5;
    std::array<double,3> coordinates{};
};
using Proposals=std::array<Crossing,6>;

double median(std::vector<double> values) {
    std::sort(values.begin(),values.end());
    size_t m=values.size()/2;
    return values.size()%2 ? values[m] : .5*(values[m-1]+values[m]);
}

std::array<double,2> background(const std::array<Point,255>& pts,int bottom,double high) {
    double scale=high-pts[bottom].y;
    std::array<double,255> z;
    for (size_t i=0;i<pts.size();++i)
        z[i]=high>pts[i].y ? std::log((high-pts[i].y)/scale) : -INFINITY;
    std::array<std::vector<double>,2> gains;
    for (int k=0;k+3<255;++k) {
        if (!(k+3<bottom-3 || k>bottom+3)) continue;
        bool up=z[k]<z[k+1] && z[k+1]<z[k+2] && z[k+2]<z[k+3];
        bool down=z[k]>z[k+1] && z[k+1]>z[k+2] && z[k+2]>z[k+3];
        if (!(up||down) || !std::isfinite(z[k]) || !std::isfinite(z[k+3])) continue;
        double best=INFINITY, value=0.;
        for (int step:{1,-1}) {
            int i=step==1?k:k+3;
            double span=pts[i+3*step].x-pts[i].x;
            double t=(pts[i+step].x-pts[i].x)/span, u=(pts[i+2*step].x-pts[i].x)/span;
            if (!(0.<t && t<u && u<1.)) continue;
            double a=z[i],b=z[i+step],c=z[i+2*step],d=z[i+3*step];
            double slope=(b-a)/t,qa=((c-b)/(u-t)-slope)/u;
            if (!(qa<0.)) continue;
            double qb=slope-qa*t,peak=-.5*qb/qa;
            if (!(d>a ? 1.<peak && peak<=9. : -8.<=peak && peak<0.)) continue;
            double err=std::abs(a+(qa+qb)-d);
            if (!(err<=0x1p-46 && err<best)) continue;
            double amp=scale*std::exp(a+.5*qb*peak);
            if (amp>0. && std::isfinite(amp)) {best=err;value=amp;}
        }
        if (value>0.) gains[up].push_back(value);
    }
    std::vector<double> all=gains[0];
    all.insert(all.end(),gains[1].begin(),gains[1].end());
    std::array<double,2> out{};
    if (!all.empty()) out[0]=median(all);
    if (!gains[0].empty() && !gains[1].empty()) {
        double a=median(gains[0]),b=median(gains[1]);
        if (std::abs(a-b)<=0x1p-24*std::max(a,b)) out[1]=.5*(a+b);
    }
    return out;
}

Proposals projected(const Bytes& paid,double native,double vertex) {
    Proposals out{};
    for (auto& c:out) c.coordinates.fill(native);
    std::array<Point,255> p;
    for (int k=0;k<255;++k) p[k]={read_double(paid.data()+16*k),read_double(paid.data()+16*k+8)};
    std::sort(p.begin(),p.end(),[](Point a,Point b){return a.x<b.x;});
    auto lower=[](Point a,Point b){return a.y<b.y;};
    int i=std::min_element(p.begin(),p.end(),lower)-p.begin();
    if (i==0 || i==254) return out;
    auto b=p[i],l=p[i-1],r=p[i+1];
    double high=std::max_element(p.begin(),p.end(),lower)->y;
    double steep=std::max((l.y-b.y)/(b.x-l.x),(r.y-b.y)/(r.x-b.x));
    if (!(steep>0. && high>b.y && std::isfinite(high-b.y) && std::isfinite(steep))) return out;
    double apex=b.y-steep*std::abs(vertex-b.x);
    auto amplitudes=background(p,i,high);
    int sign=vertex>b.x?1:-1;
    for (int side=0;side<2;++side) {
        double amp=amplitudes[side];
        if (!(amp>0. && std::isfinite(amp))) continue;
        for (int ladder=0;ladder<3;++ladder) {
            double ratio=2., hint=(high-apex)/amp;
            if (ladder) {
                int steps=ladder==1?4:8;
                ratio=1.5;
                for (int j=1;j<=steps;++j) {
                    double v=1.5+double(j)/steps;
                    if (std::abs(v-hint)<std::abs(ratio-hint)) ratio=v;
                }
            }
            double drop=ratio*amp, height=high-drop;
            double x=b.x+sign*((b.y-height)/steep);
            if (!(height<b.y && std::isfinite(drop) &&
                (sign>0 ? b.x<x && x<r.x : l.x<x && x<b.x))) continue;
            double err=std::abs(apex-height)/drop;
            auto it=std::lower_bound(windows.begin(),windows.end(),err);
            if (!std::isfinite(err) || it==windows.end()) continue;
            auto& rec=out[side*3+ladder];
            rec.window=it-windows.begin();
            std::array<double,3> choices{x,vertex+.5*(x-vertex),vertex};
            for (int a=0;a<3;++a) {
                double q=choices[a];
                if (std::none_of(p.begin(),p.end(),[q](Point point){return point.x==q;})) rec.coordinates[a]=q;
            }
        }
    }
    return out;
}
