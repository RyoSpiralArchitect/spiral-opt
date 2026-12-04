// Reuse the complete frozen five-arm paid case and append the plateau choice and evidence.
#define main archived_bilateral_program
#include "../bilateral_finish/measure.cpp"
#undef main
#include "plateau.hpp"

double read_double(const unsigned char*);
using FeatureRow=std::array<double,17>;
using Features=std::array<FeatureRow,6>;
constexpr std::array<int,6> lengths{1,2,3,4,6,8};

Features plateau_features(const unsigned char* prefix,double v) {
    std::array<Point,255> paid;
    for(int i=0;i<255;++i) paid[i]={read_double(prefix+16*i),read_double(prefix+16*i+8)};
    std::sort(paid.begin(),paid.end(),[](auto a,auto b){return a.x<b.x;});
    auto [lo,hi]=std::minmax_element(paid.begin(),paid.end(),[](auto a,auto b){return a.y<b.y;});
    Features result;
    for(auto& row:result) row.fill(-1.);
    int i=static_cast<int>(lo-paid.begin());
    if(i==0||i==254||hi->y==lo->y) return result;
    double factor=std::isfinite(hi->y-lo->y)?1.:.5;
    double span=hi->y*factor-lo->y*factor,width=paid[i+1].x-paid[i-1].x;
    auto normalized=[&](int j){return Point{(paid[j].x-lo->x)/width,(paid[j].y*factor-lo->y*factor)/span};};
    auto left=normalized(i-1),right=normalized(i+1);
    double m1=left.y/-left.x,m2=right.y/right.x,m=std::max(m1,m2);
    if(m<=0.) return result;
    double z=(v-lo->x)/width,qa=(m1+m2)/(right.x-left.x),qb=m2-qa*right.x;
    int toward=v>lo->x?1:-1;
    std::array<std::array<Point,13>,2> sides{};
    std::array<int,2> sizes{};
    for(int side=0;side<2;++side) {
        int sign=side?-toward:toward;
        for(int k=0;k<=12;++k) {
            int j=i+sign*k;
            if(j<0||j>=255) break;
            sides[side][k]=normalized(j);
            ++sizes[side];
        }
    }
    auto errors=[&](Point p,double cap,double& ev,double& eq) {
        double pv=m*(std::abs(p.x-z)-std::abs(z)),pq=p.x*(qa*p.x+qb);
        ev=std::max(ev,std::abs(p.y-std::min(cap,pv))/cap);
        eq=std::max(eq,std::abs(p.y-std::min(cap,pq))/cap);
    };
    for(int side=0;side<2;++side) for(int start=2;start<=4;++start) {
        auto& flank=sides[side];
        auto& row=result[3*side+start-2];
        if(start>=sizes[side]||flank[start].y<=0.) continue;
        double cap=flank[start].y,half=cap/m+std::abs(z);
        row[0]=cap;
        row[1]=row[2]=0.;
        for(int j=2;j<=start;++j) errors(flank[j],cap,row[1],row[2]);
        if(std::min(sizes[0],sizes[1])>=5) {
            row[3]=row[4]=0.;
            for(const auto& other:sides) for(int j=2;j<=4;++j) errors(other[j],cap,row[3],row[4]);
        }
        for(size_t k=0;k<lengths.size();++k) {
            int end=start+lengths[k];
            if(end>=sizes[side]) continue;
            double largest=0.;
            for(int j=start;j<end;++j) {
                auto a=flank[j],b=flank[j+1];
                largest=std::max(largest,std::abs((b.y-a.y)/(b.x-a.x))/m);
            }
            row[5+k]=largest;
            row[11+k]=std::abs(flank[end].x-flank[start].x)/half;
        }
    }
    return result;
}

bool protects(const Features& f) {
    // This kernel is only built when the published lock matches the verified geometry below.
    auto pass=[](const FeatureRow& r){return r[0]>0.&&r[5]==0.&&r[11]>=4.;};
    return pass(f[0])&&pass(f[3]);
}

void plateau_header(Bytes& bytes,const char* tag,const std::string& panel,uint64_t first) {
    append(bytes,tag,std::char_traits<char>::length(tag)+1);
    append(bytes,plateau_hash,sizeof(plateau_hash));
    append(bytes,panel.c_str(),panel.size()+1);append(bytes,&first,sizeof(first));
}

struct Extended {std::array<unsigned char,6> codes; unsigned char changed=0; Digest digest;};

Extended measure_plateau(const std::string& panel,uint64_t idx,const Params& params) {
    Extended row{};
    Bytes ledger;
    ledger.reserve(31000);
    plateau_header(ledger,"spiral-opt/plateau/center/v1",panel,idx);
    append(ledger,params.data(),sizeof(params));
    int cell=0;
    for(int family=0;family<3;++family) for(double width:{.015,.06}) {
        size_t start=ledger.size();
        unsigned char code;
        if(family==2) code=pay_case(Objective{params,3,width},ledger);
        else code=pay_case([&](double x){
            double u=(x-params[0])/width,t=(x-params[2])/params[3];
            return std::min({1.-std::exp(-x*x),std::pow(t,2.)-.4,(family==0?std::abs(u):u*u)-1.});
        },ledger);
        row.codes[cell]=code;
        bool eligible=(code&192)==64;
        Features f{};
        unsigned char keep=0;
        if(eligible) {
            const auto* prefix=ledger.data()+start;
            f=plateau_features(prefix,read_double(prefix+256*16));
            keep=protects(f);
        }
        row.changed|=keep<<cell++;
        ledger.push_back(keep);
        if(eligible) for(const auto& line:f) for(double value:line) write_double(ledger,value);
    }
    SHA256(ledger.data(),ledger.size(),row.digest.data());
    return row;
}

int main(int argc,char** argv) {
    try {
        require(argc==7,"measure PANEL PARAMS OUT FIRST COUNT WORKERS");
        std::string panel=argv[1],out=argv[3],tmp=out+".pending";
        int64_t first=std::stoll(argv[4]),count=std::stoll(argv[5]);
        int workers=std::stoi(argv[6]);
        require((panel=="confirm-a"||panel=="confirm-b")&&first>=0&&count>0&&first%64==0&&count%64==0&&workers>0,
                "invalid panel, group range or worker count");
        std::ifstream input(argv[2],std::ios::binary);
        input.seekg(first*sizeof(Params));
        std::ofstream output(tmp,std::ios::binary);
        require(input.good()&&output.good(),"open data");
        omp_set_num_threads(workers);
        for(int64_t at=0;at<count;at+=1024) {
            int n=static_cast<int>(std::min<int64_t>(1024,count-at));
            std::vector<Params> params(n);
            input.read(reinterpret_cast<char*>(params.data()),n*sizeof(Params));
            require(input.good(),"missing parameters");
            std::vector<Extended> rows(n);
            #pragma omp parallel for schedule(static)
            for(int i=0;i<n;++i) rows[i]=measure_plateau(panel,first+at+i,params[i]);
            for(int start=0;start<n;start+=64) {
                Bytes hashes;
                plateau_header(hashes,"spiral-opt/plateau/group/v1",panel,first+at+start);
                std::array<unsigned char,48> bits{};
                for(int i=0;i<64;++i) {
                    const auto& r=rows[start+i];
                    output.write(reinterpret_cast<const char*>(r.codes.data()),6);
                    for(int j=0;j<6;++j) bits[(6*i+j)/8]|=((r.changed>>j)&1)<<((6*i+j)%8);
                    append(hashes,r.digest.data(),r.digest.size());
                }
                output.write(reinterpret_cast<const char*>(bits.data()),bits.size());
                Digest digest;
                SHA256(hashes.data(),hashes.size(),digest.data());
                output.write(reinterpret_cast<const char*>(digest.data()),digest.size());
            }
        }
        output.close();require(!output.fail(),"failed to write groups");
        std::filesystem::rename(tmp,out);
    } catch(const std::exception& ex){std::cerr<<ex.what()<<"\n";return 1;}
}
