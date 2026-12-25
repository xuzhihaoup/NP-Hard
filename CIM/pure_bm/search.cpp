// Focused local heat-bath search for a generic pair energy, used ONLY for solving.
// Tables can be asymmetric. No labels, hard relations or legality checks.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

struct Link {
    int peer, stride, outer;
    const double *table;
    double weight;
};

extern "C" double solve(int n, int d, int edges, int count, int chains, int moves,
                        uint64_t seed, const int *triples, const double *weights,
                        const double *tables, const int *fixed, int *out) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0.,1.);
    std::vector<std::vector<Link>> incident(n);
    std::vector<double> base(count), width(count), fields(n*d), prob(d);
    for (int t=0;t<count;t++) {
        auto p=tables+t*d*d;
        auto mm=std::minmax_element(p,p+d*d);
        base[t]=*mm.first;
        width[t]=*mm.second-base[t];
    }
    double scale=1e-9;
    for (int e=0;e<edges;e++) {
        int i=triples[3*e], j=triples[3*e+1], t=triples[3*e+2];
        auto p=tables+t*d*d;
        incident[i].push_back({j,1,d,p,weights[e]});
        incident[j].push_back({i,d,1,p,weights[e]});
        scale=std::max(scale,width[t]*weights[e]);
    }
    std::vector<int> x(n), free, pool(n);
    for (int i=0;i<n;i++) if(fixed[i]<0) free.push_back(i);
    double best=INFINITY;
    for (int c=0;c<chains;c++) {
        for (int i=0;i<n;i++)
            x[i]=fixed[i]<0 ? std::uniform_int_distribution<int>(0,d-1)(rng) : fixed[i];
        std::fill(fields.begin(),fields.end(),0.);
        double energy=0.;
        for(int e=0;e<edges;e++) {
            int i=triples[3*e], j=triples[3*e+1], t=triples[3*e+2];
            auto p=tables+t*d*d;
            energy+=weights[e]*p[x[i]*d+x[j]];
            // Removing the constant minimum affects only the choice of site.
            for (int a=0;a<d;a++) {
                fields[i*d+a]+=weights[e]*(p[a*d+x[j]]-base[t]);
                fields[j*d+a]+=weights[e]*(p[x[i]*d+a]-base[t]);
            }
        }
        if (energy<best) {best=energy; std::copy(x.begin(),x.end(),out);}
        for (int s=0;s<moves && !free.empty();s++) {
            int size=0;
            for (int i:free)
                if (fields[i*d+x[i]]>0.5*scale) pool[size++]=i;
            int k=size ? pool[std::uniform_int_distribution<int>(0,size-1)(rng)]
                       : free[std::uniform_int_distribution<int>(0,free.size()-1)(rng)];
            const double *f=fields.data()+k*d;
            double temp=scale*(0.40-0.24*s/moves), lo=*std::min_element(f,f+d), z=0.;
            for(int a=0;a<d;a++) {
                prob[a]=std::exp((lo-f[a])/temp);
                z+=prob[a];
            }
            double r=uniform(rng)*z;
            int a=0;
            while (a<d-1 && r>=prob[a]) {r-=prob[a];++a;}
            int old=x[k];
            if (old==a) continue;
            energy+=f[a]-f[old];
            x[k]=a;
            for (const auto &link:incident[k]) {
                if (fixed[link.peer]>=0) continue;
                auto dest=fields.data()+link.peer*d;
                auto next=link.table+a*link.outer, prev=link.table+old*link.outer;
                for (int j=0;j<d;j++)
                    dest[j]+=link.weight*(next[j*link.stride]-prev[j*link.stride]);
            }
            if (energy<best-1e-9) {best=energy; std::copy(x.begin(),x.end(),out);}
        }
    }
    return best;
}
