// Random-scan single-bit heat bath for an arbitrary symmetric binary polynomial.
// The modal coupling times the number of other active bits is computed once.
// No task name, graph semantics, feasibility test, target value or repair.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
struct Neighbor { int idx; double weight; };

extern "C" void graph_gibbs(int n, int chains,int steps, uint64_t seed, double common,
    const double *b,const double *matrix,const double *temp,
    uint8_t *states,uint8_t *best,double *energies) {
    std::vector<std::vector<Neighbor>> nb(n);
    for(int i=0;i<n;++i)for(int j=0;j<n;++j) {
        double delta=matrix[i*n+j]-common;
        if(i!=j && delta!=0.)nb[i].push_back({j,delta});
    }
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0.,1.);
    std::vector<int> order(n);
    std::vector<double> field(n);
    for(int c=0;c<chains;++c){
        auto x=states+c*n, win=best+c*n;
        std::copy(x,x+n,win);
        std::copy(b,b+n,field.begin());
        std::iota(order.begin(),order.end(),0);
        double e=0.;
        int ones=0;
        for(int i=0;i<n;++i)if(x[i]){
            e+=field[i]+common*ones++;
            for(auto l:nb[i])field[l.idx]+=l.weight;
        }
        double low=e;
        for(int step=0;step<steps;step++){
            std::shuffle(order.begin(),order.end(),rng);
            for(int i:order){
                double cost=field[i]+common*(ones-x[i]);
                double p=1./(1.+std::exp(std::clamp(cost/temp[step],-700.,700.)));
                int value=uniform(rng)<p;
                int delta=value-x[i];
                if(delta){
                    x[i]=value;ones+=delta;e+=delta*cost;
                    for(auto l:nb[i])field[l.idx]+=delta*l.weight;
                }
            }
            if(e<low-1e-8) {
                low=e;
                std::copy(x,x+n,win);
            }
        }
        energies[c]=low;
    }
}
