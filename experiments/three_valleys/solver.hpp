// Batch implementation of the published fixed-two / fixed-four parent and its observed-only last-call choices.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace observed {
constexpr int capacity=512;
struct Point { double x,y; };
struct Valley { double x,y; int used=0; bool parabolic=false; };
struct Gap { int size, rank; double a,c; };
inline auto key(const Gap& g) { return std::tuple{-g.size,g.rank,g.a,g.c}; }
inline bool later(const Gap& a,const Gap& b) { return key(a)>key(b); }
inline void require(bool b, const char* msg) { if (!b) throw std::runtime_error(msg); }

struct GridOrder {
    std::array<int,capacity> rank{}, by_rank{};
    explicit GridOrder(int m) {
        double target=m*(std::sqrt(5.)-1)*.5;
        int stride=1;
        for (int i=1;i<m;++i)
            if (std::gcd(i,m)==1 && std::abs(i-target)<std::abs(stride-target)) stride=i;
        for (int i=0;i<m;++i) {
            int j=(m/2+i*stride)%m;
            rank[j]=i;
            by_rank[i]=j;
        }
    }
};
inline const GridOrder& grid_order(int n) {
    static const GridOrder small(207),large(463);
    return n==208?small:large;
}

inline double vertex(Point a,Point b,Point c) {
    if (!(a.x<b.x && b.x<c.x) || b.y>std::min(a.y,c.y)) return NAN;
    double w=c.x-a.x, s=std::max({std::abs(a.y),std::abs(b.y),std::abs(c.y)});
    if (s==0) return NAN;
    double l=(b.x-a.x)/w, r=(c.x-b.x)/w, dl=a.y/s-b.y/s, dr=c.y/s-b.y/s;
    double den=2*(r*dl+l*dr);
    if (den<=0) return NAN;
    double f=(r*r*dl-l*l*dr)/den;
    if (!(-l<f && f<r)) return NAN;
    double x=b.x+w*f, magnitude=std::abs(b.x);
    double ulp=std::nextafter(magnitude,INFINITY)-magnitude;
    if (!(a.x<x && x<c.x) || std::min({x-a.x,std::abs(x-b.x),c.x-x})<=std::max(w/64,4*ulp))
        return NAN;
    return x;
}

struct LastChoice { double v; bool height; unsigned char count; };

struct State {
    int n, size=0, calls=0, cursor=0, heap_size=0, live=0, streak=0, best_time=-1;
    double low,high,span,best=INFINITY,highest=-INFINITY;
    const GridOrder& order;
    std::array<Point,capacity> points{},history{};
    std::array<double,capacity> grid{};
    std::array<bool,capacity> split{};
    std::array<Gap,100> heap{};
    std::array<Valley,5> valleys{};

    State(double l,double h,int budget):n(budget-48),low(l),high(h),span(h-l),order(grid_order(n)) {}
    int locate(double x) const {
        return std::lower_bound(points.begin(),points.begin()+size,x,
                                [](Point q,double z){return q.x<z;})-points.begin();
    }
    void paid(Point p) {
        require(std::isfinite(p.y) && calls<capacity && low<=p.x && p.x<=high,"invalid callback");
        if (p.y<best) {best=p.y; best_time=calls;}
        highest=std::max(highest,p.y);
        history[calls++]=p;
    }
    template<class F> void scout(const F& fun) {
        for (int i=0;i<n;++i) {
            double x=i==n-1 ? high : std::min(high,low+span*(double(i)/(n-1)));
            grid[i]=x;
            points[i]={x,fun(x)};
            paid(points[i]);
            // On this frozen panel every scout interval shares the same published width bin.
            if (i) require(std::lrint((x-grid[i-1])/span*(n-1)*1000000)==1000000,"scout bin");
        }
        size=n;
        reopen(true);
    }
    bool steep(Point a,Point b,Point c) const {
        double shoulder=std::max(a.y,c.y);
        return shoulder>b.y && (shoulder-b.y)/(highest-best)>=8*(std::max(b.x-a.x,c.x-b.x)/span);
    }
    static bool earlier(Valley a,Valley b) { return a.y<b.y || (a.y==b.y && a.x<b.x); }
    void admit(Point p) {
        // Keep the four lowest eligible minima, with the original x-order tie break.
        valleys[live++]={p.x,p.y};
        if (live==5) {
            auto worst=std::max_element(valleys.begin(),valleys.begin()+live,earlier);
            *worst=valleys[--live];
        }
    }
    void reopen(bool filter) {
        live=0;
        if (best==highest) return;
        for (int i=0;i<size;) {
            int j=i;
            while (j+1<size && points[j+1].y==points[i].y) ++j;
            int mid=(i+j)/2;
            if ((i==0 || points[i-1].y>points[i].y) && (j+1==size || points[j+1].y>points[j].y) &&
                (!filter || steep(points[std::max(0,mid-1)],points[mid],points[std::min(size-1,mid+1)])))
                admit(points[mid]);
            i=j+1;
        }
    }
    Gap explore() {
        while (cursor<n-1 && split[order.by_rank[cursor]]) ++cursor;
        require(cursor<n-1,"grid exhausted");
        int j=order.by_rank[cursor];
        Gap original{1000000,cursor,grid[j],grid[j+1]};
        while (heap_size && later(original,heap[0])) {
            std::pop_heap(heap.begin(),heap.begin()+heap_size,later);
            Gap g=heap[--heap_size];
            if (points[locate(g.c)-1].x==g.a) return g;
        }
        ++cursor;
        return original;
    }
    void push_gap(double a, double c, int rank) {
        double w=c-a, x=a+w*.5;
        if (!(a<x && x<c)) return;
        // Untouched full-width intervals always remain. Smaller bins can never win in 48 steps.
        int bin=std::lrint((w/span)*(n-1)*1000000);
        if (bin<1000000) return;
        heap[heap_size++]={bin,rank,a,c};
        std::push_heap(heap.begin(),heap.begin()+heap_size,later);
    }
    void insert(Point p) {
        int i=locate(p.x);
        require(i>0 && i<size && p.x<points[i].x,"duplicate or outside paid coordinate");
        int g=std::lower_bound(grid.begin(),grid.begin()+n,p.x)-grid.begin()-1;
        split[g]=true;
        push_gap(points[i-1].x,p.x,order.rank[g]);
        push_gap(p.x,points[i].x,order.rank[g]);
        std::move_backward(points.begin()+i,points.begin()+size,points.begin()+size+1);
        points[i]=p;
        ++size;
    }
    template<class F> void step(const F& fun, bool terminal) {
        while (live && (terminal || streak<3)) {
            auto top=std::min_element(valleys.begin(),valleys.begin()+live,earlier);
            int i=locate(top->x);
            Point a=points[std::max(i-1,0)],b=points[i],c=points[std::min(i+1,size-1)];
            double x=terminal || !top->parabolic ? vertex(a,b,c) : NAN;
            bool parabolic=std::isfinite(x);
            if (!parabolic) {
                bool left_first=b.x-a.x>=c.x-b.x;
                const double golden=(3.-std::sqrt(5.))/2.;
                for (bool left:{left_first,!left_first}) {
                    double end=left?a.x:c.x;
                    double trial=b.x+(end-b.x)*golden;
                    if (std::min(b.x,end)<trial && trial<std::max(b.x,end)) {x=trial;break;}
                }
            }
            if (std::isfinite(x)) {
                Point p{x,fun(x)};
                paid(p);insert(p);
                ++streak;top->parabolic=parabolic;
                if (p.y<top->y) {top->x=x;top->y=p.y;}
                if (++top->used==(terminal?16:12)) *top=valleys[--live];
                return;
            }
            *top=valleys[--live];
        }
        Gap g=explore();
        Point a=points[locate(g.a)],c=points[locate(g.c)];
        double x=g.a+(g.c-g.a)*.5;
        Point p{x,fun(x)};
        paid(p);insert(p);streak=0;
        if (p.y<std::min(a.y,c.y)) {
            auto end=std::remove_if(valleys.begin(),valleys.begin()+live,[&](Valley v){return v.x==a.x || v.x==c.x;});
            live=end-valleys.begin();
            if (terminal || steep(a,p,c)) admit(p);
        }
    }
    int cutoff() const {
        int i=0;
        while (points[i].y!=best) ++i;
        int j=i;
        while (j+1<size && points[j+1].y==best) ++j;
        i=(i+j)/2;
        Point a=points[std::max(0,i-1)],b=points[i],c=points[std::min(size-1,i+1)];
        double width=c.x-a.x, l=b.x-a.x, r=c.x-b.x, range=highest-best;
        auto depth=[&](double y){return range==0?0.:(y-best)/range;};
        auto before=[&](int k) {
            double y=INFINITY;
            for (int h=0;h<calls-k;++h) y=std::min(y,history[h].y);
            return depth(y);
        };
        double shoulder=std::max(depth(a.y),depth(c.y)), gain24=before(24);
        bool early=gain24 && before(4)/gain24>=.5 && shoulder>=.25;
        if (!early && std::max(l,r)/span*(n-1)<=1./32) {
            double far_best=INFINITY;
            double spacing=span/(n-1);
            for (int h=0;h<size;++h)
                if ((h<i && points[h].x<=b.x-spacing) || (h>i && points[h].x>=b.x+spacing))
                    far_best=std::min(far_best,points[h].y);
            early=std::isfinite(far_best) && depth(far_best)>=.5;
        }
        if (!early) {
            int ties=0;
            for (int h=1;h<size;++h) ties+=points[h-1].y==points[h].y;
            return (calls-1-best_time<=16 && double(ties)/(size-1)<=.5)?4:2;
        }
        double x=vertex(a,b,c);
        if (!std::isfinite(x) || std::min(l,r)/std::max(l,r)>.25) return 4;
        double u=(a.x-b.x)/width,v=(c.x-b.x)/width,f=(x-b.x)/width;
        double p=u*(u-2*f),q=v*(v-2*f),div=std::max(p,q);
        double gain=div>0 ? std::min(1.,(p>=q?depth(a.y):depth(c.y))*(f*f)/div) : 0.;
        return gain>=1./256?2:4;
    }
    unsigned char valley_count() const {
        double threshold=(highest-best)/16., separation=4*(span/(n-1));
        if (threshold==0) return 0;
        double peak=points[0].y, previous=-INFINITY;
        int trough=-1,count=0;
        for (int i=1;i<size;++i) {
            double y=points[i].y;
            if (trough<0) {
                peak=std::max(peak,y);
                if (peak-y>=threshold) trough=i;
            } else if (y<points[trough].y) trough=i;
            else if (y-points[trough].y>=threshold) {
                if (points[trough].x-previous>=separation) {++count;previous=points[trough].x;}
                peak=y;trough=-1;
            }
        }
        return static_cast<unsigned char>(count);
    }
    LastChoice choice() const {
        int i=0;
        while (points[i].y!=best) ++i;
        if (i==0 || i+1==size || std::min(points[i-1].y,points[i+1].y)<=best) return {NAN,false,0};
        Point a=points[i-1],b=points[i],c=points[i+1];
        double dl=b.x-a.x,dr=c.x-b.x,w=c.x-a.x;
        auto h=[&](int j){return (points[j].y-best)/(highest-best);};
        double hl=h(i-1),hr=h(i+1),sl=hl*(dr/w),sr=hr*(dl/w);
        bool left=sl>=sr;
        double sym=NAN;
        if (std::max(sl,sr)>0) sym=left ? b.x+.5*dr*(1.-sr/sl) : b.x-.5*dl*(1.-sl/sr);
        if (!(a.x<sym && sym<c.x && sym!=b.x)) sym=NAN;
        double ref=left?hl:hr,ref_w=left?dl:dr,edge=0.;
        auto flank=[&](int side) {
            int outer=i+2*side,inner=i+side;
            if (outer<0 || outer>=size) return std::pair{0.,0.};
            double y=h(outer),rise=y-h(inner),ow=std::abs(points[outer].x-points[inner].x);
            edge=std::max(edge,y);
            if (std::min({ref,rise,ref_w,ow})<=0) return std::pair{0.,0.};
            double height=std::max(ref,rise),width=std::max(ref_w,ow);
            double p=(ref/height)*(ow/width),q=(rise/height)*(ref_w/width);
            if (std::max(p,q)==0) return std::pair{0.,0.};
            return std::pair{std::min(p,q)/std::max(p,q),q/(p+q)};
        };
        auto l=flank(-1),r=flank(1);
        double radius=std::max(dl,dr)/span*(n-1);
        bool height=(edge<=.97 && std::max(l.second,r.second)<=.75) ||
                    (radius>=.45 && (left?r.first:l.first)>=.8);
        return {sym,height,valley_count()};
    }
};
} // namespace observed
