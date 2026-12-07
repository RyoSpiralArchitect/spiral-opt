using Wings=std::array<double,12>;
Wings shoulder_errors(const Bytes& paid,double apex) {
    std::array<Point,255> p;
    for(int j=0;j<255;++j) p[j]={read_double(paid.data()+16*j),read_double(paid.data()+16*j+8)};
    std::sort(p.begin(),p.end(),[](Point a,Point b){return a.x<b.x;});
    auto less=[](Point a,Point b){return a.y<b.y;};
    int best=std::min_element(p.begin(),p.end(),less)-p.begin();
    double high=std::max_element(p.begin(),p.end(),less)->y,depth=high-apex;
    std::array<double,255> z;
    for(int k=0;k<255;++k) z[k]=high>p[k].y ? std::log((high-p[k].y)/depth) : -INFINITY;
    Wings out;out.fill(2.);
    constexpr std::array<double,6> tol{0x1p-46,0x1p-36,0x1p-26,0x1p-18,0x1p-12,0x1p-8};
    for(int k=0;k<252;++k) {
        if(!(k+3<best-3 || k>best+3)) continue;
        bool rising=z[k]<z[k+1] && z[k+1]<z[k+2] && z[k+2]<z[k+3];
        bool falling=z[k]>z[k+1] && z[k+1]>z[k+2] && z[k+2]>z[k+3];
        if(!(rising||falling) || !std::isfinite(z[k]) || !std::isfinite(z[k+3])) continue;
        for(int step:{1,-1}) {
            int i=step==1?k:k+3;
            double span=p[i+3*step].x-p[i].x;
            double t=(p[i+step].x-p[i].x)/span, u=(p[i+2*step].x-p[i].x)/span;
            double a=z[i],b=z[i+step],c=z[i+2*step],d=z[i+3*step];
            double slope=(b-a)/t, qa=((c-b)/(u-t)-slope)/u;
            if(!(qa<0.)) continue;
            double qb=slope-qa*t, peak=-.5*qb/qa;
            if(!(d>a ? 1.<peak && peak<=9. : -8.<=peak && peak<0.)) continue;
            double residual=std::abs(a+(qa+qb)-d),height=a+.5*qb*peak;
            if(residual>tol.back() || height>=1.) continue;
            double error=std::abs(2.*std::exp(height)-1.);
            for(int j=0;j<6;++j) if(residual<=tol[j]) {
                int idx=6*int(rising)+j;out[idx]=std::min(out[idx],error);
            }
        }
    }
    return out;
}
