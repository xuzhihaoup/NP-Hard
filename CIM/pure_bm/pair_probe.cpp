// Diagnostic two-bit heat bath on a learned binary polynomial. Each sweep
// pairs variables independently of their current values. All four states
// (00, 01, 10, 11) remain available, even for a repulsive pair.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

extern "C" void pair_probe(int n, int batch, int steps, int linked, uint64_t seed,
        const double* w, const double* bias, const double* temp, uint8_t* x0,
        uint8_t* best0) {
    std::vector<std::vector<int>> adj(n);
    for(int i=0;i<n;i++) for(int j=0;j<n;j++)
        if(w[i*n+j]!=0.) adj[i].push_back(j);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unif(0.,1.);
    std::vector<int> order(n),used(n),candidates(n);
    std::vector<double> h(n);
    for(int c=0;c<batch;c++) {
        auto x=x0+c*n, best=best0+c*n;
        std::iota(order.begin(),order.end(),0);
        std::copy(x,x+n,best);
        std::copy(bias,bias+n,h.begin());
        for(int i=0;i<n;i++) if(x[i]) for(int j:adj[i]) h[j]+=w[i*n+j];
        double cost=0.,low=0.;
        auto change=[&](int i,int value){
            int delta=value-x[i];
            if(delta==0)return;
            cost+=delta*h[i];
            x[i]=value;
            for(int j:adj[i]) h[j]+=delta*w[i*n+j];
        };
        for(int t=0;t<steps;t++) {
            std::shuffle(order.begin(),order.end(),rng);
            std::fill(used.begin(),used.end(),0);
            for(int pos=0;pos<n;pos++){
                const int i=order[pos];
                if(used[i])continue;
                used[i]=1;
                int j=-1;
                if(linked){
                    int count=0;
                    for(int b:adj[i]) if(!used[b]) candidates[count++]=b;
                    if(count)j=candidates[std::uniform_int_distribution<int>(0,count-1)(rng)];
                } else if(pos+1<n) j=order[pos+1];
                if(j<0){
                    change(i,unif(rng)<1./(1.+std::exp(std::clamp(h[i]/temp[t],-700.,700.))));
                    continue;
                }
                used[j]=1;
                double edge=w[i*n+j],a=h[i]-edge*x[j],b=h[j]-edge*x[i];
                double e[4]={0.,b,a,a+b+edge};
                double v=*std::min_element(e,e+4),z=0.;
                for(auto &p:e) {p=std::exp((v-p)/temp[t]);z+=p;}
                double draw=unif(rng)*z;
                int k=0;
                while(k<3 && draw>=e[k]) draw-=e[k++];
                change(i,k/2);
                change(j,k%2);
            }
            if(cost<low-1e-9) {low=cost;std::copy(x,x+n,best);}
        }
    }
}
