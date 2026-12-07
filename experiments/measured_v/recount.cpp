// Scalar integer aggregation of the compact, per-case outcome ledger.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
using U=uint64_t;
constexpr int slots=54, roles=9, pairs=7, extras=6, populations=7;
using Bins=std::array<U,roles*4+pairs*16+extras>;
constexpr int against[pairs][2]={{8,3},{6,3},{8,6},{8,5},{7,3},{2,1},{8,2}};
struct Policy {int stencil,distance,balance,window,action;};
Policy policy(int id) {
    if(id<=0 || id>648) throw std::runtime_error("expected a fixed probe rule");
    int pre=(id-1)/9, terminal=(id-1)%9;
    return {pre/9,(pre/3)%3,pre%3,terminal?(terminal-1)/2:0,terminal?(terminal-1)%2+1:0};
}
int main(int argc,char** argv) {
    static_assert(std::endian::native==std::endian::little);
    try {
        if(argc!=4) throw std::runtime_error("recount INPUT CENTERS DIAGNOSTIC > COUNTS");
        FILE* src=std::strcmp(argv[1],"-")?std::fopen(argv[1],"rb"):stdin;
        int n=std::stoi(argv[2]);Policy p=policy(std::stoi(argv[3]));
        if(!src || !n || n%256 || !p.action) throw std::runtime_error("invalid inputs");
        std::array<Bins,slots> hist{};
        U squares[populations][2][3]{},check[4][5]{},cumulative[5]{};
        std::array<std::array<uint32_t,slots>,256> batch{};
        for(int start=0;start<n;start+=256) {
            if(std::fread(batch.data(),sizeof(batch),1,src)!=1) throw std::runtime_error("truncated words");
            for(int i=0;i<256;++i) {
                int diffs[populations][2][3]{};
                for(int s=0;s<slots;++s) {
                    uint32_t w=batch[i][s];
                    int flags=(w>>16)&127;
                    if(flags&(32|8)) flags|=128;
                    bool use=(flags&(1<<p.stencil)) && int((w>>23)&3)>=p.distance && int((w>>25)&3)>=p.balance;
                    auto grade=[&](int offset){return int((w>>offset)&3);};
                    int old=grade(4),v=grade(8),native=grade(2),early=grade(6);
                    int ret=use?std::max(early,native):old;
                    auto corrected=[&](int act) {
                        return use && int((w>>27)&7)<=p.window && bool(w&(1u<<(29+act)));
                    };
                    auto chosen=[&](int act) {return corrected(act)?grade(act==1?10:12):ret;};
                    int alt=chosen(3-p.action),candidate=chosen(p.action);
                    int values[roles]={grade(0),native,use?early:native,old,v,grade(14),ret,alt,candidate};
                    auto& h=hist[s];
                    for(int j=0;j<roles;++j) ++h[4*j+values[j]];
                    for(int j=0;j<pairs;++j) ++h[roles*4+j*16+4*values[against[j][0]]+values[against[j][1]]];
                    bool witness=old<2 && v>=2;
                    int ex[extras]={int(use),int(corrected(p.action)),witness,witness&&use,witness&&candidate>=2,witness&&candidate>=3};
                    for(int j=0;j<extras;++j) h[roles*4+pairs*16+j]+=ex[j];
                    int group=s<24?(s/6==2?1:-1):(s-24)/6+2;
                    bool primary=s>=6 && s<24 && s%6<2;
                    if(s%6>=2) group=-1;
                    for(int pop:{primary?0:-1,group}) if(pop>=0) {
                        for(int j=0;j<3;++j) {
                            diffs[pop][0][j]+=(candidate>j)-(old>j);
                            diffs[pop][1][j]+=(candidate>j)-(ret>j);
                        }
                    }
                    if(primary) {
                        cumulative[0]+=candidate>=2&&old<2;cumulative[1]+=candidate<2&&old>=2;
                        cumulative[2]+=witness;cumulative[3]+=witness&&candidate>=2;
                    }
                }
                for(int g=0;g<populations;++g) for(int k=0;k<2;++k) for(int j=0;j<3;++j)
                    squares[g][k][j]+=U(diffs[g][k][j]*diffs[g][k][j]);
                if((start+i+1)%(n/4)==0) {
                    cumulative[4]=squares[0][0][1];
                    std::copy_n(cumulative,5,check[(start+i+1)/(n/4)-1]);
                }
            }
        }
        if(std::fgetc(src)!=EOF || std::ferror(src)) throw std::runtime_error("extra or unreadable words");
        if(std::fwrite(hist.data(),sizeof(hist),1,stdout)!=1 || std::fwrite(squares,sizeof(squares),1,stdout)!=1 ||
           std::fwrite(check,sizeof(check),1,stdout)!=1 || std::fflush(stdout)) throw std::runtime_error("counter write");
        if(src!=stdin) std::fclose(src);
    } catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
}
