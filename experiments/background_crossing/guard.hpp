
using GuardFeatures=std::array<double,4>;
GuardFeatures guard_features(const Bytes& paid,double vertex,const Crossing& model,const std::array<double,6>& profile) {
    constexpr GuardFeatures missing{-1.,0.,0.,-1.};
    if (model.window==5) return missing;
    std::array<Point,255> p;
    for(int k=0;k<255;++k) p[k]={read_double(paid.data()+16*k),read_double(paid.data()+16*k+8)};
    std::sort(p.begin(),p.end(),[](Point a,Point b){return a.x<b.x;});
    auto lower=[](Point a,Point b){return a.y<b.y;};
    int i=std::min_element(p.begin(),p.end(),lower)-p.begin();
    if (i<3 || i+3>=255) return missing;
    Point b=p[i]; double high=std::max_element(p.begin(),p.end(),lower)->y;
    double steep=std::max((p[i-1].y-b.y)/(b.x-p[i-1].x),(p[i+1].y-b.y)/(p[i+1].x-b.x));
    double drop=2*background(p,i,high)[0],h=high-drop;
    if (!(b.y-steep*std::abs(vertex-b.x)<h && h<b.y)) return missing;
    int sign=vertex>b.x?1:-1;
    double cross=b.x+sign*((b.y-h)/steep),left=std::max(p[i-3].y,p[i-2].y),right=std::max(p[i+2].y,p[i+3].y);
    auto error=[&](double x,double slope,double power) {
        double worst=0.;
        for (int j:{-3,-2,-1,1,2,3}) {
            double value=std::min(j<0?left:right,h+std::pow(slope*std::abs(p[i+j].x-x),power));
            worst=std::max(worst,std::abs(value-p[i+j].y)/drop);
        }
        return worst;
    };
    double linear=error(cross,steep,1.),dx=std::abs(p[i-sign].x-b.x);
    std::array<double,3> matches{};int j=0;
    for (double power:{1.5,2.,3.}) {
        double lo=std::pow(b.y-h,1./power),hi=std::pow(p[i-sign].y-h,1./power),best=2.;
        for (double same:{1.,-1.}) {
            double gradient=(hi-same*lo)/dx;
            if (gradient<=0.) continue;
            double x=b.x+sign*same*lo/gradient;
            if(p[i-1].x<x && x<p[i+1].x) best=std::min(best,error(x,gradient,power));
        }
        matches[j++]=best;
    }
    return {linear,matches[1],*std::min_element(matches.begin(),matches.end()),profile[5]==0.?profile[4]:-1.};
}
