// Offline labels only. Input contains the edges from each vertex to its preceding
// w positions (low bit = newest). The inference solver never sees this order.
#include <algorithm>
#include <cstdint>
#include <vector>

extern "C" void band_optima(int n, int w, const int* prev, int complement, int* out) {
    const int neg=-1000000000,states=1<<w,cap=states-1;
    // Retain cardinality for dense graphs: cut(complement) = k(n-k)-cut(original).
    int cols=complement?n+1:1;
    std::vector<int> cut(states*cols,neg),next(cut);
    std::vector<int> ind(states,neg),clique(ind), next_ind(ind), next_clique(ind);
    cut[0]=0; ind[0]=0;clique[0]=0;
    int c=0;
    for(int i=0;i<n;i++){
        std::fill(next.begin(),next.end(),neg);
        std::fill(next_ind.begin(),next_ind.end(),neg);
        std::fill(next_clique.begin(),next_clique.end(),neg);
        for(int mask=0;mask<states;++mask){
            int inside=__builtin_popcount(mask&prev[i]);
            for(int bit=0;bit<=1;bit++){
                int dest=((mask<<1)|bit)&cap;
                if(!bit||inside==0)
                    next_ind[dest]=std::max(next_ind[dest],ind[mask]+bit);
                // A clique spans at most w+1 positions. Record its size before
                // dropping the oldest bit; keep feasibility of the suffix only.
                if(clique[mask]>=0 && (!bit || (mask & ~prev[i])==0)){
                    c=std::max(c,__builtin_popcount(mask)+bit);
                    next_clique[dest]=0;
                }
                int added=bit?__builtin_popcount(prev[i])-inside:inside;
                if(complement)added=-added;
                auto dst=next.data()+dest*cols+(complement?bit:0);
                auto src=cut.data()+mask*cols;
                for(int k=0;k<=(complement?i:0);++k)
                    dst[k]=std::max(dst[k],src[k]+added);
            }
        }
        cut.swap(next);ind.swap(next_ind);clique.swap(next_clique);
    }
    int best=0;
    for(int mask=0;mask<states;mask++)for(int k=0;k<cols;k++)
        best=std::max(best,cut[mask*cols+k]+k*(n-k));
    int a=*std::max_element(ind.begin(),ind.end());
    out[0]=complement?c:a;
    out[1]=best;
    out[2]=complement?a:c;
    out[3]=n-out[0];
}
