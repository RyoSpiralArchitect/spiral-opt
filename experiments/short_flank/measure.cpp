// The paid case and both predecessor geometry routines come verbatim from their locked sources.
#include "paid.hpp"
#include "short.hpp"

struct Profile {
    unsigned char status=0,side=2;
    std::array<double,4> initial{-1.,-1.,-1.,-1.};
    std::array<std::array<double,4>,24> runs{};
};

Profile short_profile(const unsigned char* prefix,double v,const Features& old) {
    Profile p;
    if(old[0][0]<=0.||old[3][0]<=0.||old[0][5]<0.||old[3][5]<0.||old[0][11]<0.||old[3][11]<0.) return p;
    p.side=old[3][11]>old[0][11];
    const auto& anchor=old[3*p.side]; const auto& short_side=old[3*(1-p.side)];
    p.initial={anchor[11],short_side[11],anchor[5],short_side[5]};
    p.status=anchor[11]==short_side[11]?1:anchor[11]<4.?2:anchor[5]!=0.?3:4;
    if(p.status!=4) return p;
    std::array<Point,255> paid;
    for(int i=0;i<255;++i) paid[i]={read_double(prefix+16*i),read_double(prefix+16*i+8)};
    std::sort(paid.begin(),paid.end(),[](auto a,auto b){return a.x<b.x;});
    auto [lo,hi]=std::minmax_element(paid.begin(),paid.end(),[](auto a,auto b){return a.y<b.y;});
    int i=static_cast<int>(lo-paid.begin());
    double factor=std::isfinite(hi->y-lo->y)?1.:.5,yr=hi->y*factor-lo->y*factor,w=paid[i+1].x-paid[i-1].x;
    auto norm=[&](int j){return Point{(paid[j].x-lo->x)/w,(paid[j].y*factor-lo->y*factor)/yr};};
    auto left=norm(i-1),right=norm(i+1);
    double steep=std::max(left.y/-left.x,right.y/right.x);
    int toward=v>lo->x?1:-1,sign=p.side?toward:-toward;
    auto origin=norm(i+2*sign),prior=origin;
    double half=origin.y/steep+std::abs((v-lo->x)/w);
    double denom=std::max(origin.y,anchor[0]),largest=0.,own=0.,common=std::abs(origin.y-anchor[0])/denom;
    for(int d=1;d<=24;++d) {
        int j=i+(2+d)*sign;
        auto& row=p.runs[d-1];
        if(j<0||j>=255){row={-1.,-1.,-1.,-1.};continue;}
        auto q=norm(j);
        largest=std::max(largest,std::abs((q.y-prior.y)/(q.x-prior.x))/steep);
        own=std::max(own,std::abs(q.y-origin.y)/origin.y);
        common=std::max(common,std::abs(q.y-anchor[0])/denom);
        row={std::abs(q.x-origin.x)/half,largest,own,common};prior=q;
    }
    return p;
}

unsigned char accepted_depth(const Profile& p) {
    // Built only when the published lock equals this precise rule.
    return p.status==4&&p.initial[1]<10.&&p.runs[1][0]>=10.&&p.runs[1][1]==0.?2:0;
}

void short_header(Bytes& bytes,const char* tag,const std::string& panel,uint64_t first) {
    append(bytes,tag,std::char_traits<char>::length(tag)+1);
    append(bytes,short_hash,sizeof(short_hash));append(bytes,panel.c_str(),panel.size()+1);append(bytes,&first,sizeof(first));
}

struct CandidateCenter {
    std::array<unsigned char,6> codes{},depths{};
    unsigned char plateau=0;
    Digest digest{};
};

CandidateCenter short_center(const std::string& panel,uint64_t idx,const Params& params) {
    Bytes ledger; ledger.reserve(36500);
    short_header(ledger,"spiral-opt/short-flank/center/v1",panel,idx);append(ledger,params.data(),sizeof(params));
    CandidateCenter rec;
    int col=0;
    for(int family=0;family<3;++family) for(double width:{.015,.06}) {
        size_t at=ledger.size();
        unsigned char code;
        if(family==2) code=pay_case(Objective{params,3,width},ledger);
        else code=pay_case([&](double x){
            double u=(x-params[0])/width,t=(x-params[2])/params[3];
            return std::min({1.-std::exp(-x*x),std::pow(t,2.)-.4,(family==0?std::abs(u):u*u)-1.});
        },ledger);
        rec.codes[col]=code;
        bool eligible=(code&192)==64;
        if(eligible) {
            const auto* prefix=ledger.data()+at;
            double v=read_double(prefix+256*16);
            Features pf=plateau_features(prefix,v);
            bool kept=protects(pf);
            Profile profile;
            if(!kept) profile=short_profile(prefix,v,pf);
            ledger.push_back(kept);
            for(const auto& row:pf) for(double x:row) write_double(ledger,x);
            rec.plateau|=static_cast<unsigned char>(kept)<<col;
            if(!kept) rec.depths[col]=accepted_depth(profile);
            ledger.push_back(rec.depths[col]);
            if(!kept) {
                ledger.push_back(profile.status);ledger.push_back(profile.side);
                for(double x:profile.initial) write_double(ledger,x);
                if(profile.status==4) for(const auto& row:profile.runs) for(double x:row) write_double(ledger,x);
            }
        } else {
            ledger.push_back(0);ledger.push_back(0);
        }
        ++col;
    }
    SHA256(ledger.data(),ledger.size(),rec.digest.data());
    return rec;
}

int main(int argc,char** argv) {
    try {
        require(argc==7,"measure PANEL PARAMS OUT FIRST COUNT WORKERS");
        std::string panel=argv[1],out=argv[3],tmp=out+".pending";
        int64_t first=std::stoll(argv[4]),count=std::stoll(argv[5]);int workers=std::stoi(argv[6]);
        require((panel=="confirm-a"||panel=="confirm-b")&&first>=0&&count>0&&first%64==0&&count%64==0&&workers>0,"invalid slice");
        std::ifstream input(argv[2],std::ios::binary);input.seekg(first*sizeof(Params));
        std::ofstream file(tmp,std::ios::binary);
        require(input.good()&&file.good(),"open files");omp_set_num_threads(workers);
        for(int64_t at=0;at<count;at+=1024) {
            int n=static_cast<int>(std::min<int64_t>(1024,count-at));
            std::vector<Params> params(n);input.read(reinterpret_cast<char*>(params.data()),n*sizeof(Params));
            require(input.good(),"missing parameters");
            std::vector<CandidateCenter> rows(n);
            #pragma omp parallel for schedule(static)
            for(int i=0;i<n;++i) rows[i]=short_center(panel,first+at+i,params[i]);
            for(int g=0;g<n;g+=64) {
                Bytes hashes;short_header(hashes,"spiral-opt/short-flank/group/v1",panel,first+at+g);
                std::array<unsigned char,48> bits{};
                for(int i=0;i<64;++i) {
                    auto& r=rows[g+i];file.write(reinterpret_cast<const char*>(r.codes.data()),6);
                    for(int j=0;j<6;++j) bits[(6*i+j)/8]|=((r.plateau>>j)&1)<<((6*i+j)%8);
                    append(hashes,r.digest.data(),r.digest.size());
                }
                file.write(reinterpret_cast<const char*>(bits.data()),bits.size());
                for(int i=0;i<64;++i) file.write(reinterpret_cast<const char*>(rows[g+i].depths.data()),6);
                Digest digest;SHA256(hashes.data(),hashes.size(),digest.data());
                file.write(reinterpret_cast<const char*>(digest.data()),digest.size());
            }
        }
        file.close();require(!file.fail(),"write failed");std::filesystem::rename(tmp,out);
    } catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
