// Native labels x with a separate four-reference block. No puzzle-specific rules.
// A physical configuration has data spins r[0]*code(x), and four spins r.
// At fixed x, the references are sampled jointly from all 16 sign patterns.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

static int mismatch(int mask) {
    int k = 0;
    for (int j=1; j<4; ++j) k += ((mask >> j) ^ mask) & 1;
    return k;
}

extern "C" void native_refs(int n,int d,int chains,int steps,uint64_t seed,
    const int *ptr,const int *dst,const double *tables,const double *bias,
    const double *ref_cost,const double *sync,const double *temperatures,
    int *current,int *best,int *initial_masks,int *best_masks,int dynamic,
    int *mixed_after,int *mixed_visits,double *best_cost) {
    std::mt19937_64 rng(seed), rr(seed ^ 0x8baacf72849a1131ULL);
    std::uniform_real_distribution<double> uniform(0.,1.);
    std::uniform_int_distribution<int> insertion(0,n);
    std::vector<int> order(n);
    std::vector<double> f(d), prob(d);
    for(int b=0;b<chains;++b) {
        int *x=current+b*n, *win=best+b*n;
        int mask=initial_masks[b], k=mismatch(mask);
        std::iota(order.begin(),order.end(),0);
        std::copy(x,x+n,win);
        double base=0.,field=0.;
        for (int i=0;i<n;++i) {
            field+=ref_cost[i*d+x[i]];
            base+=bias[i*d+x[i]];
            for (int e=ptr[i];e<ptr[i+1];++e)
                base+=.5*tables[e*d*d+x[i]*d+x[dst[e]]];
        }
        double lowest=base+k*field+sync[k];
        best_masks[b]=mask;
        for(int step=0;step<steps;++step) {
            std::shuffle(order.begin(),order.end(),rng);
            // Independent random stream preserves the exact original label RNG.
            int at=dynamic ? insertion(rr) : -1;
            double T=temperatures[step];
            for(int j=0;j<=n;++j){
                if(j==at) {
                    double weights[16],low=INFINITY,z=0.;
                    for(int a=0;a<16;++a) {
                        int m=mismatch(a);
                        weights[a]=m*field+sync[m];
                        low=std::min(low,weights[a]);
                    }
                    for(auto &w:weights) { w=std::exp((low-w)/T); z+=w; }
                    double draw=uniform(rr)*z;
                    mask=0;
                    while(mask<15 && draw>=weights[mask]) draw-=weights[mask++];
                    k=mismatch(mask);
                    mixed_after[b]+=(k>0);
                }
                if(j==n) break;
                int i=order[j],old=x[i];
                mixed_visits[b]+=(k>0);
                for(int a=0;a<d;++a) f[a]=bias[i*d+a]+k*ref_cost[i*d+a];
                for(int e=ptr[i];e<ptr[i+1];++e){
                    const auto *t=tables+e*d*d+x[dst[e]];
                    for(int a=0;a<d;++a) f[a]+=t[a*d];
                }
                double low=*std::min_element(f.begin(),f.end()), z=0.;
                for(int a=0;a<d;++a) {prob[a]=std::exp((low-f[a])/T); z+=prob[a];}
                double r=uniform(rng)*z;
                int a=0;
                while(a<d-1 && r>=prob[a]) r-=prob[a++];
                double change=ref_cost[i*d+a]-ref_cost[i*d+old];
                base+=f[a]-f[old]-k*change;
                field+=change;
                x[i]=a;
            }
            double total=base+k*field+sync[k];
            if(total<lowest-1e-9) {
                lowest=total;
                best_masks[b]=mask;
                std::copy(x,x+n,win);
            }
        }
        best_cost[b]=lowest;
    }
}
