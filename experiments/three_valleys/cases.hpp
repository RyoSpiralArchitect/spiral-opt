// The frozen benchmark objectives. Fields follow prepare.PARAM; solver code sees only a callback.
#pragma once
#include <algorithm>
#include <cmath>
#include <array>
#include <utility>

struct Objective {
    const std::array<double, 13>& p;
    int family;
    double width;

    std::pair<double,double> bounds() const {
        if (family >= 4 && family <= 7)
            return {p[9] - 16*p[10], p[9] + 16*p[10]};
        return {-16.,16.};
    }
    double gap(double y) const {
        return family >= 4 && family <= 7 ? std::max(0., (y-(p[11]-p[12]))/p[12]) : std::max(0., y+1);
    }
    static double bump(double u, double skew=0.) {
        if (std::abs(u) >= 1) return 0.;
        double sq = u*u;
        return std::exp(-sq*(1+skew*u)/(1-sq));
    }
    double operator()(double x) const {
        double c=p[0], d=p[2], w=width;
        if (family == 8)
            return 1-2*bump((x-c)/(3*w), .5*p[1])-1.35*bump((x-d)/(.45*p[3]))-.8*bump(x/.35);
        if (family == 0) {
            double t=x-c;
            return std::abs(t)<w ? std::pow(t/w,2.)-1 : 1.;
        }
        if (family <= 3) {
            double t=x-c, bg=1-std::exp(-x*x);
            if (family == 1) return std::min(bg,std::pow(t/w,2.)-1);
            if (family == 2) return std::min(bg,std::pow(t/((p[1]*t>0?.5:1.5)*w),2.)-1);
            double u=t/w;
            return std::min({bg,u*u-1+p[4]*std::pow(std::sin(p[5]*u),2.),std::pow((x-d)/p[3],2.)-.4});
        }
        auto [lo,hi] = bounds();
        double z=x==lo ? -16. : x==hi ? 16. : (x-p[9])/p[10];
        double t=z-c,h=z-d;
        double latent;
        switch (family) {
        case 4:
            latent=std::min(.12+.025*std::abs(z)+.28*std::pow(std::sin(.8*z),2.),-1+std::abs(t)/w);
            break;
        case 5: {
            double q=(t*h)/(std::abs(d-c)*w);
            latent=-1+2*q*q/(1+q*q)+.52*t*t/(t*t+h*h);
            break;
        }
        case 6: {
            double distance=.5*std::log1p(std::pow(t/(4*w),2.));
            double theta=p[6]*t+p[8]*t*t;
            latent=-1+distance+.65*std::pow(std::sin(theta),2.)/(1+.02*t*t);
            break;
        }
        default: {
            double center=std::copysign(16.-w*p[7],c);
            latent=std::min(.08+.003*std::pow(z-d,2.)+.03*std::pow(std::sin(z),2.),
                            -1+std::pow(std::log1p(std::abs(z-center)/w),2.));
        }
        }
        return p[11]+p[12]*latent;
    }
};
