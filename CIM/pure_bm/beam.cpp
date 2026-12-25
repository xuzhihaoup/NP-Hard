// Beam search for symmetric K_ij(a,b)=w_ij V(a,b), w_ij >= 0.
// No task dimensions or domain rules. Variables may be clamped or free.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

struct State {
    std::vector<int> x;
    std::vector<double> field;
    double cost;
};
struct Choice { double bound; int parent, site, value; };

extern "C" double beam(int n, int d, int width, const double *w, const double *v,
                        const int *given,int *out) {
    const double lo=*std::min_element(v,v+d*d);
    const double scale=std::max(1e-12,*std::max_element(w,w+n*n) *
                                  (*std::max_element(v,v+d*d)-lo));
    // Shift each pair by its minimum. Its residual is nonnegative.
    std::vector<double> table(d*d);
    for (int i=0;i<d*d;i++) table[i]=v[i]-lo;
    std::vector<State> states(1),next;
    states[0].x.assign(n,-1);
    states[0].field.assign(n*d,0.);
    states[0].cost=0.;
    auto assign=[&](State &s,int i,int a) {
        s.cost+=s.field[i*d+a];
        s.x[i]=a;
        for(int j=0;j<n;j++) if(s.x[j]<0) {
            for(int b=0;b<d;b++) s.field[j*d+b]+=w[i*n+j]*table[a*d+b];
        }
    };
    int left=n;
    double offset=0.;
    for(int i=0;i<n;i++) {
        if(given[i]>=0) { assign(states[0],i,given[i]); left--; }
        for(int j=i+1;j<n;j++) offset+=lo*w[i*n+j];
    }
    std::vector<Choice> pool;
    for(;left>0;left--) {
        pool.clear();
        for(int h=0;h<(int)states.size();h++) {
            const State &s=states[h];
            // Visit the variable with the fewest plausible values first. Use a
            // smooth inverse-square weight for ranking sites, never forbid a value.
            int site=-1;
            double smallest=INFINITY;
            for(int j=0;j<n;j++) if(s.x[j]<0) {
                const double *f=s.field.data()+j*d;
                double low=*std::min_element(f,f+d),sum=0.;
                for(int b=0;b<d;b++) {
                    const double z=(f[b]-low)*5./scale;
                    sum+=1./(1.+z*z);
                }
                if(sum<smallest){ site=j;smallest=sum; }
            }
            // Lower bound after inserting this variable: exact assigned cost +
            // min field of every remaining site. Free-free residuals are >= 0.
            for(int a=0;a<d;a++) {
                double bound=s.cost+s.field[site*d+a];
                for(int j=0;j<n;j++) if(j!=site && s.x[j]<0) {
                    const double *f=s.field.data()+j*d;
                    const double weight=w[site*n+j];
                    double low=INFINITY;
                    for(int b=0;b<d;b++)
                        low=std::min(low,f[b]+weight*table[a*d+b]);
                    bound+=low;
                }
                pool.push_back({bound,h,site,a});
            }
        }
        const int keep=std::min(width,(int)pool.size());
        std::partial_sort(pool.begin(),pool.begin()+keep,pool.end(),
            [](const Choice &a,const Choice &b){return a.bound<b.bound;});
        next.resize(keep);
        for(int j=0;j<keep;j++) {
            const auto &c=pool[j];
            next[j]=states[c.parent];
            assign(next[j],c.site,c.value);
        }
        next.swap(states);
    }
    std::copy(states[0].x.begin(),states[0].x.end(),out);
    return states[0].cost+offset;
}
