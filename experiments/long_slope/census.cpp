// Reevaluate both possible endpoints on every still-vetoed case, then record its paid geometry.
#include "../three_valleys/solver.hpp"
#include "../three_valleys/cases.hpp"
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
#include <omp.h>
#include <unistd.h>

namespace fs = std::filesystem;
using observed::require;
using observed::State;
using Group = std::array<unsigned char, 848>;
using Mask = std::array<unsigned char, 48>;
using Params = std::array<double, 13>;

struct Slope {
    std::uint32_t center;
    std::uint8_t cell, code;
    std::int8_t side;
    std::uint8_t reserved;
    double ratio, long_span, short_span;
};
static_assert(sizeof(Slope) == 32 && offsetof(Slope, ratio) == 8);
struct Measurement {
    int side = 0;
    double ratio = 0., long_span = 0., short_span = 0.;
    bool exterior = false;
};

Measurement geometry(const State& state, double vertex) {
    auto begin = state.points.begin();
    auto best = std::min_element(begin, begin + state.size, [](auto a, auto b) { return a.y < b.y; });
    int i = int(best - begin);
    if (i < 3 || i + 3 >= state.size) return {};
    double width = state.points[i+1].x - state.points[i-1].x;
    double range = state.highest - best->y;
    auto x = [&](int j) { return (state.points[j].x - best->x) / width; };
    auto y = [&](int j) { return (state.points[j].y - best->y) / range; };
    double inner = std::max(y(i-1) / -x(i-1), y(i+1) / x(i+1));
    if (!(inner > 0.) || !(y(i-2) > 0.) || !(y(i+2) > 0.)) return {};
    double apex = std::abs((vertex - best->x) / width);
    auto span = [&](int side, int n) {
        double half = y(i + 2*side) / inner + apex;
        return std::abs(x(i + (2+n)*side) - x(i + 2*side)) / half;
    };
    double left = span(-1, 1), right = span(1, 1);
    if (left == right || std::max(left, right) < 4.) return {};
    int side = left > right ? -1 : 1;
    int near = i + 2*side, far = i + 3*side;
    double ratio = (y(far) - y(near)) / std::abs(x(far) - x(near)) / inner;
    if (ratio != 0.) return {side, ratio, std::max(left,right), std::min(left,right), false};

    // The incumbent's short-side exterior window applies only to its flat long side.
    int extra = i - 4*side;
    if (extra < 0 || extra >= state.size || std::min(left,right) >= 6.5) return {};
    if (y(i-2*side) != y(i-3*side) || y(i-3*side) != y(extra)) return {};
    double reach = span(-side, 2);
    Measurement result;
    result.exterior = 6.744140625 <= reach && reach < 6.748046875;
    return result;
}

int category(double best) {
    double gap = std::max(0., best + 1.);
    return int(gap <= .001) + int(gap <= .01);
}

template<class F> Measurement measure(F objective, unsigned code) {
    State state(-16., 16., 256);
    state.scout(objective);
    for (int j=0; j<44; ++j) state.step(objective, false);
    int cutoff = state.cutoff();
    for (int j=0; j<3; ++j) {
        if (j == 4-cutoff) state.reopen(false);
        state.step(objective, j >= 4-cutoff);
    }
    require(state.calls == 255 && state.size == 255, "prefix length");
    double vertex = state.choice().v, prefix_best = state.best;
    require(std::isfinite(vertex), "expected V proposal");
    auto result = geometry(state, vertex);
    state.step(objective, true);
    require(state.calls == 256 && state.history[255].x != vertex, "distinct last coordinates");
    unsigned score = category(state.best) | (category(std::min(prefix_best, objective(vertex))) << 2);
    require(score == (code & 15), "endpoint category mismatch");
    return result;
}

struct Census {
    Mask exterior{};
    std::vector<Slope> slopes;
    unsigned examined = 0;
};

Census scan(const Group& group, const Params* params, std::uint32_t first) {
    Census result;
    for (int pos=0; pos<384; ++pos) {
        auto code = group[pos];
        if ((code & 240) != 112 || (group[384+pos/8] >> (pos%8) & 1) || group[432+pos]) continue;
        ++result.examined;
        int cell = pos % 6, family = cell/2;
        double width = cell % 2 ? .06 : .015;
        const auto& p = params[pos/6];
        Measurement m;
        if (family == 2) m = measure(Objective{p,3,width}, code);
        else m = measure([&](double x) {
            double u = (x-p[0])/width, t = (x-p[2])/p[3];
            return std::min({1.-std::exp(-x*x), std::pow(t,2.)-.4, (family == 0 ? std::abs(u) : u*u)-1.});
        }, code);
        if (m.exterior) result.exterior[pos/8] |= 1U << (pos%8);
        if (m.side) result.slopes.push_back({first+unsigned(pos/6),std::uint8_t(cell),code,
                             std::int8_t(m.side),0,m.ratio,m.long_span,m.short_span});
    }
    return result;
}

int main(int argc, char** argv) {
    try {
        require(argc == 5, "census PARENT.bin PANEL.params OUT_PREFIX WORKERS");
        static_assert(std::endian::native == std::endian::little);
        auto bytes = fs::file_size(argv[1]);
        auto groups = bytes / sizeof(Group);
        require(bytes % sizeof(Group) == 0 && groups*64 <= UINT32_MAX, "group size");
        require(fs::file_size(argv[2]) == groups*64*sizeof(Params), "parameter size");
        int workers = std::stoi(argv[4]);
        require(workers > 0, "positive worker count");
        omp_set_num_threads(workers);
        std::ifstream parent(argv[1],std::ios::binary), params(argv[2],std::ios::binary);
        std::string prefix = argv[3], temp = prefix + "." + std::to_string(getpid());
        std::ofstream ext(temp+".ext",std::ios::binary), slopes(temp+".slopes",std::ios::binary);
        require(parent && params && ext && slopes, "open census streams");
        constexpr unsigned batch = 512;
        std::vector<Group> old(batch);
        std::vector<Params> input(batch*64);
        std::vector<Census> rows(batch);
        std::uint64_t examined = 0, eligible = 0;
        for (std::uint64_t start=0; start<groups; start+=batch) {
            int n = int(std::min<std::uint64_t>(batch,groups-start));
            parent.read(reinterpret_cast<char*>(old.data()),n*sizeof(Group));
            params.read(reinterpret_cast<char*>(input.data()),n*64*sizeof(Params));
            require(parent.good() && params.good(), "short input");
            #pragma omp parallel for schedule(static)
            for (int j=0; j<n; ++j) rows[j] = scan(old[j],input.data()+64*j,std::uint32_t(64*(start+j)));
            for (int j=0; j<n; ++j) {
                auto& row = rows[j];
                ext.write(reinterpret_cast<const char*>(row.exterior.data()),48);
                if (!row.slopes.empty()) slopes.write(reinterpret_cast<const char*>(row.slopes.data()),row.slopes.size()*sizeof(Slope));
                examined += row.examined;
                eligible += row.slopes.size();
            }
        }
        ext.close(); slopes.close();
        require(!ext.fail() && !slopes.fail(), "write census");
        fs::rename(temp+".ext",prefix+".ext");
        fs::rename(temp+".slopes",prefix+".slopes");
        std::cout << examined << " still vetoed, " << eligible << " nonflat long intervals\n";
    } catch (const std::exception& e) {std::cerr << e.what() << '\n'; return 1;}
}
