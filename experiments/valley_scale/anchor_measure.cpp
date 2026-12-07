// Included after the original measure implementation, with a separately frozen selection.
#include <optional>
#include "shoulder.hpp"
using Five=std::array<double,5>;
struct Peak {double x,y;};
std::optional<Peak> extremum(double left,double middle,double right,double dl,double dr) {
    double up=(middle-left)/dl, down=(right-middle)/dr;
    double curve=(down-up)/(dl+dr);
    if(!(curve<0.)) return {};
    double g=down-curve*dr,x=-.5*g/curve;
    if(-dl<x && x<dr) return Peak{x,middle+.5*g*x};
    return {};
}

std::optional<double> quartic(Five t,Five c,double x) {
    for(int order=1;order<5;++order)
        for(int j=4;j>=order;--j) c[j]=(c[j]-c[j-1])/(t[j]-t[j-order]);
    auto at=[&](double a) {
        double v=c[4],g=0.,h=0.;
        for(int k=3;k>=0;--k) {
            double u=a-t[k];h=h*u+2.*g;g=g*u+v;v=v*u+c[k];
        }
        return std::array<double,3>{v,g,h};
    };
    for(int j=0;j<3;++j) {
        auto [v,g,h]=at(x);(void)v;
        if(!(h<0)) return {};
        double u=x-g/h;
        x=u<=t[1]?(x+t[1])*.5:u>=t[3]?(x+t[3])*.5:u;
    }
    auto [v,g,h]=at(x);(void)g;
    if(h<0 && t[1]<x && x<t[3]) return v;
    return {};
}

Five troughs(const Bytes& paid,double apex) {
    std::array<Point,255> pts;
    for(int j=0;j<255;++j) pts[j]={read_double(paid.data()+16*j),read_double(paid.data()+16*j+8)};
    std::sort(pts.begin(),pts.end(),[](Point a,Point b){return a.x<b.x;});
    auto by_height=[](Point a,Point b){return a.y<b.y;};
    int b=std::min_element(pts.begin(),pts.end(),by_height)-pts.begin();
    double high=std::max_element(pts.begin(),pts.end(),by_height)->y,depth=high-apex;
    Five errors{2.,2.,2.,2.,2.};
    for(int j=1;j<254;++j) {
        if(std::abs(j-b)<4 || !(pts[j].y<std::min(pts[j-1].y,pts[j+1].y))) continue;
        double scale=std::max(pts[j].x-pts[j-1].x,pts[j+1].x-pts[j].x);
        double dl=(pts[j].x-pts[j-1].x)/scale, dr=(pts[j+1].x-pts[j].x)/scale;
        double u[3];for(int a=0;a<3;++a) u[a]=(high-pts[j+a-1].y)/depth;
        auto raw=extremum(u[0],u[1],u[2],dl,dr);
        if(raw) {
            errors[0]=std::min(errors[0],std::abs(2.*raw->y-1.));
            if(j>=2 && j+2<255) {
                Five t,values;
                for(int k=0;k<5;++k) {
                    t[k]=(pts[j+k-2].x-pts[j].x)/scale;
                    values[k]=(high-pts[j+k-2].y)/depth;
                }
                auto v=quartic(t,values,raw->x);
                if(v) errors[4]=std::min(errors[4],std::abs(2.*v.value()-1.));
            }
        }
        if(*std::min_element(u,u+3)<=0.) continue;
        for(int k=1;k<=3;++k) {
            double z[3];
            for(int a=0;a<3;++a) z[a]=k==1?std::sqrt(u[a]):k==2?std::log(u[a]):-1./u[a];
            auto point=extremum(z[0],z[1],z[2],dl,dr);
            if(!point) continue;
            double v=point->y;
            if(k==1) v*=v;
            else if(k==2) {if(v>=1.) continue;v=std::exp(v);}
            else {if(v>=0.) continue;v=-1./v;}
            errors[k]=std::min(errors[k],std::abs(2.*v-1.));
        }
    }
    return errors;
}

void companion(std::string mode,std::string params,std::string features,std::string path) {
    std::ifstream source(params,std::ios::binary),file(features,std::ios::binary);
    require(source.good() && file.good() && fs::file_size(features)%sizeof(Row)==0,"companion inputs");
    std::string tmp=path+".pending";
    std::ofstream output(tmp,std::ios::binary);
    auto wing_path=fs::path(path).replace_extension(".wings");
    auto wing_tmp=wing_path.string()+".pending";
    std::ofstream wings(wing_tmp,std::ios::binary);
    std::vector<Row> rows(1024);
    while(file.read(reinterpret_cast<char*>(rows.data()),sizeof(Row)*rows.size()) || file.gcount()) {
        int n=file.gcount()/sizeof(Row);
        std::vector<Params> p(n);std::vector<Five> extra(n);std::vector<Wings> arm(n);
        for(int j=0;j<n;++j) {
            source.seekg(uint64_t(rows[j].center)*sizeof(Params));
            source.read(reinterpret_cast<char*>(p[j].data()),sizeof(Params));require(source.good(),"companion parameters");
        }
        #pragma omp parallel for schedule(static)
        for(int j=0;j<n;++j) {
            Row& row=rows[j];Bytes paid;
            bool old=mode=="dev";
            Case c=old?Case{row.slot/6,(row.slot%6)/2,row.slot%2?.06:.015,.4}:cells.at(row.slot);
            auto r=evaluate(p[j],row.center,c.pi,c.family*2,paid,c.width,c.depth);
            auto ref=describe(row.center,row.slot,r,paid);
            require(std::memcmp(&ref,&row,sizeof(Row))==0,"mismatched paid feature");
            extra[j]=troughs(paid,row.data[6]);
            arm[j]=shoulder_errors(paid,row.data[6]);
        }
        output.write(reinterpret_cast<char*>(extra.data()),sizeof(Five)*n);
        wings.write(reinterpret_cast<char*>(arm.data()),sizeof(Wings)*n);
    }
    output.close();require(output.good(),"write companion");fs::rename(tmp,path);
    wings.close();require(wings.good(),"write shoulders");fs::rename(wing_tmp,wing_path);
}

int main(int argc,char** argv) {
    try {
        require(argc==6 || argc==7,"anchors dev|standard|altered PARAMS FEATURES OUTPUT THREADS, or challenge PANEL PARAMS OUTPUT COUNT THREADS");
        std::string mode=argv[1];
        int threads=std::stoi(argv[argc-1]);require(threads>0,"workers");omp_set_num_threads(threads);
        changed_background=(mode=="challenge" || mode=="altered");
        if(changed_background) cells=std::vector<Case>(cells.end()-6,cells.end());
        if(mode=="challenge" && argc==7) fresh(argv[2],argv[3],argv[4],std::stoul(argv[5]));
        else if(argc==6 && (mode=="dev" || mode=="standard" || mode=="altered"))
            companion(mode,argv[2],argv[3],argv[4]);
        else throw std::invalid_argument("mode or arity");
    } catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
}
