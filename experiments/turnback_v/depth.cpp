// Reconstruct only the two depth-intervention slots. Bind every group to the first pass.
int main(int argc, char** argv) {
    try {
        require(argc==5,"expected PARAMS GROUPS OUTPUT WORKERS");
        int workers=std::stoi(argv[4]);
        require(workers>0,"positive worker count required");
        omp_set_num_threads(workers);
        constexpr uint32_t n=16777216;
        std::ifstream input(argv[1],std::ios::binary),groups(argv[2],std::ios::binary);
        std::ofstream out(argv[3],std::ios::binary);
        require(fs::file_size(argv[1])==n*sizeof(Params),"wrong parameters");
        uint64_t extra=0, keys=0;
        for (uint32_t start=0;start<n;start+=group_size) {
            std::array<Params,group_size> params;
            std::array<std::array<turnback::Case,2>,group_size> batch;
            std::array<std::array<uint8_t,2>,group_size> alternatives{};
            input.read(reinterpret_cast<char*>(params.data()),sizeof(params));
            Digest digest;
            turnback::Total expected{};
            groups.read(reinterpret_cast<char*>(digest.data()),sizeof(digest));
            groups.read(reinterpret_cast<char*>(expected.data()),sizeof(expected));
            require(input.good() && groups.good(),"group read");
            #pragma omp parallel for schedule(static)
            for (int j=0;j<group_size;++j) {
                Bytes paid,trace;
                paid.reserve(4500);
                trace.reserve(4500);
                for (int k=0;k<2;++k) {
                    trace.clear();
                    batch[j][k]=turnback::describe_case(params[j],start+j,30+k,paid,trace);
                    alternatives[j][k]=trace[2];
                }
            }
            turnback::Total actual{};
            for (int j=0;j<group_size;++j) for (int k=0;k<2;++k) {
                const auto& c=batch[j][k].counts;
                for (int t=0;t<7;++t) actual[30+k][t]+=c[t];
                extra+=c[6];
                if (c[4]) {
                    require((c[0]+c[1])==1 && alternatives[j][k]>=2,"target grades");
                    put(out,Query{start+j,uint8_t(30+k),uint8_t(c[1]),alternatives[j][k],0});
                    ++keys;
                }
            }
            for (int s:{30,31}) require(actual[s]==expected[s],"group counters differ");
        }
        out.close();
        require(out.good() && groups.peek()==EOF,"write or trailing groups");
        std::cout << keys << " targets " << extra << " extra calls\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
