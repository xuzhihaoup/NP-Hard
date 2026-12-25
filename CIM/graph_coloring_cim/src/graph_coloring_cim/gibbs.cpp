// Random-order node-block heat bath. No colouring rules, repairs or labels.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

extern "C" void gibbs(int n, int q, int chains, int steps, uint64_t seed,
                     const int *ptr, const int *dst, const double *tables,
                     const double *bias, const double *temp, int *x0,
                     int *best0, int keep, int *history) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0.,1.);
    std::vector<int> order(n);
    std::vector<double> cost(q),p(q);
    for (int b=0; b<chains; ++b) {
        int *x=x0+b*n, *best=best0+b*n;
        std::iota(order.begin(),order.end(),0);
        std::copy(x,x+n,best);
        // Only energy differences are needed to pick each chain's best state.
        double energy=0., lowest=0.;
        for (int s=0; s<steps; ++s) {
            std::shuffle(order.begin(),order.end(),rng);
            for (int i:order) {
                for(int a=0;a<q;++a) cost[a]=bias[i*q+a];
                for(int e=ptr[i];e<ptr[i+1];++e) {
                    const double *table=tables+e*q*q+x[dst[e]];
                    for(int a=0;a<q;++a) cost[a]+=table[a*q];
                }
                double m=*std::min_element(cost.begin(),cost.end()),sum=0.;
                for(int a=0;a<q;++a) {
                    p[a]=std::exp((m-cost[a])/temp[s]);
                    sum+=p[a];
                }
                double r=uniform(rng)*sum;
                int a=0;
                while(a<q-1 && r>=p[a]) {r-=p[a];++a;}
                energy+=cost[a]-cost[x[i]];
                x[i]=a;
            }
            if(energy<lowest-1e-9) {
                lowest=energy;
                std::copy(x,x+n,best);
            }
            if(s>=steps-keep)
                std::copy(x,x+n,history+((s-steps+keep)*chains+b)*n);
        }
    }
}
