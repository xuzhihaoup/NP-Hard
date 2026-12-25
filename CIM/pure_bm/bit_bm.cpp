// Random-scan binary Gibbs on arbitrary unordered bit pairs. The kernel has no
// notion of digit, square, occupancy, answer, or legal encodings.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

struct Link { int j; double cost; };

extern "C" void sweep_bits(int n, int e, int batch, int steps, uint64_t seed,
                           const int* pairs, const double* costs, const double* b,
                           const double* temperatures, uint8_t* states, uint8_t* best) {
    std::vector<std::vector<Link>> nb(n);
    for (int p=0;p<e;++p) {
        if (costs[p]==0.) continue;
        int i=pairs[2*p], j=pairs[2*p+1];
        nb[i].push_back({j,costs[p]});
        nb[j].push_back({i,costs[p]});
    }
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0.,1.);
    std::vector<int> order(n);
    std::vector<double> field(n);
    for (int c=0;c<batch;++c) {
        auto x=states+n*c, win=best+n*c;
        std::iota(order.begin(),order.end(),0);
        std::copy(x,x+n,win);
        std::copy(b,b+n,field.begin());
        for (int i=0;i<n;++i)
            if(x[i]) for (auto l:nb[i]) field[l.j]+=l.cost;
        double energy=0.,minimum=0.;
        for (int step=0;step<steps;++step) {
            std::shuffle(order.begin(),order.end(),rng);
            for (int i:order) {
                double p=1./(1.+std::exp(std::clamp(field[i]/temperatures[step],-700.,700.)));
                int value=uniform(rng)<p;
                int delta=value-x[i];
                if (!delta) continue;
                energy+=delta*field[i];
                x[i]=value;
                for (auto l:nb[i]) field[l.j]+=delta*l.cost;
            }
            if (energy<minimum-1e-9) {
                minimum=energy;
                std::copy(x,x+n,win);
            }
        }
    }
}
