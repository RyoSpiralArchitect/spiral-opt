// Physical benchmark parameters. The decision kernel only receives paid observations.
struct Landscape { int regime=0; double amplitude=1., depth=1.; };
thread_local Landscape landscape;

double offset(uint64_t bits, uint64_t salt) {
    uint64_t x=bits+salt;
    x=(x^(x>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    x=(x^(x>>27))*UINT64_C(0x94d049bb133111eb);
    x^=x>>31;
    double u=double(x>>11)*0x1p-53;
    return u<.5 ? -(.08+.14*(2*u)) : .08+.14*(2*u-1);
}

Landscape shape(double center, int regime) {
    auto bits=std::bit_cast<uint64_t>(center);
    double a=(regime==1 || regime==3 || regime==4) ? 1.+offset(bits,UINT64_C(0x9e3779b97f4a7c15)) : 1.;
    double d=(regime==2 || regime==3) ? 1.+offset(bits,UINT64_C(0xd1b54a32d192ed03)) : 1.;
    return {regime,a,regime==4 ? 2*a-1. : d};
}

double altered_value(const Params& p, int family, double width, double x) {
    double z=x*x,u=(x-p[0])/width,t=(x-p[2])/p[3];
    double bg=1.-landscape.amplitude*std::exp(landscape.regime==5 ? -z-.04*z*z : -z);
    double well=(family==0 ? std::abs(u) : u*u)-landscape.depth;
    if (family==2) well+=p[4]*std::pow(std::sin(p[5]*u),2.);
    return std::min({bg,std::pow(t,2.)-.4,well});
}
