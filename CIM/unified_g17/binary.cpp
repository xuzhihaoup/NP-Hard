// Single-site random-scan Gibbs on a symmetric, zero-diagonal binary graph.
// No information about puzzles, categories, legal assignments or candidate groups.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

extern "C" void run_binary(int n,int chains,const uint8_t *graph,double A,const double *bias,
    int steps,const double *temps,int keep,uint64_t seed,uint8_t *x0,
    uint8_t *best0,uint8_t *samples){
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> uniform(0.,1.);
    std::vector<std::vector<int>> edges(n);
    for(int i=0;i<n;i++)for(int j=0;j<n;j++)if(graph[i*n+j])edges[i].push_back(j);
    std::vector<int> order(n),counts(n);
    for(int b=0;b<chains;b++){
        uint8_t *x=x0+b*n,*best=best0+b*n;
        std::iota(order.begin(),order.end(),0);
        std::fill(counts.begin(),counts.end(),0);
        for(int i=0;i<n;i++)if(x[i])for(int j:edges[i])counts[j]++;
        double e=0,minimum=0;
        std::copy(x,x+n,best);
        for(int t=0;t<steps;t++){
            std::shuffle(order.begin(),order.end(),gen);
            for(int i:order){
                double field=A*counts[i]+bias[i];
                double prob=1./(1.+std::exp(std::clamp(field/temps[t],-700.,700.)));
                int bit=uniform(gen)<prob,change=bit-x[i];
                if(!change)continue;
                x[i]=bit;
                e+=change*field;
                for(int j:edges[i])counts[j]+=change;
            }
            if(e<minimum-1e-9){
                minimum=e;
                std::copy(x,x+n,best);
            }
            if(t>=steps-keep)
                std::copy(x,x+n,samples+((t-steps+keep)*chains+b)*n);
        }
    }
}
