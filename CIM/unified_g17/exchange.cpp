// Energy-only local search on the learned graph. No colour, digit, geometry,
// target assignment or constraint-type information is passed to this kernel.
#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

extern "C" int exchange(int n,const uint8_t* graph,const int32_t* fixed_neighbors,
                        uint64_t seed,int attempts,int budget,int bound,double kick,
                        uint8_t* best,int64_t* stats) {
    using std::vector;
    std::mt19937_64 rng(seed);
    vector<vector<int>> adj(n),bins(n+1);
    vector<int> allowed;
    for (int i=0;i<n;i++) if(!fixed_neighbors[i]) {
        allowed.push_back(i);
        for(int j=0;j<n;j++) if(graph[i*n+j] && !fixed_neighbors[j]) adj[i].push_back(j);
    }
    vector<int> position(n),cost(n);
    vector<uint8_t> x(n);
    int maximum=0;
    auto put=[&](int i) {
        auto& bin=bins[cost[i]];
        position[i]=static_cast<int>(bin.size());
        bin.push_back(i);
    };
    auto pop=[&](int i) {
        auto& bin=bins[cost[i]];
        int j=bin.back();
        bin[position[i]]=j;
        position[j]=position[i];
        bin.pop_back();
    };
    auto shift=[&](int i,int d) {
        if(!x[i]) pop(i);
        cost[i]+=d;
        if(!x[i]) put(i);
    };
    std::fill(best,best+n,0);
    for(int c=0;c<attempts && maximum<bound;c++) {
        ++stats[0];
        for(auto& bin:bins) bin.clear();
        std::fill(x.begin(),x.end(),0);
        std::fill(cost.begin(),cost.end(),0);
        for(int i:allowed) put(i);
        int size=0, avoid=-1;
        for(int t=0;t<budget && maximum<bound;t++){
            ++stats[1];
            int d=0;
            if(bins[0].empty()){
                d=1;
                // On plateaus allow occasional uphill moves, then greedily refill.
                if(n>=2 && !bins[2].empty() && std::bernoulli_distribution(kick)(rng)) d=2;
                while(d<=n && bins[d].empty()) d++;
                if(d>n)break;
            }
            auto& bin=bins[d];
            int idx=std::uniform_int_distribution<int>(0,int(bin.size())-1)(rng);
            int i=bin[idx];
            if(i==avoid && bin.size()>1)i=bin[(idx+1)%bin.size()];
            avoid=-1;
            // Keep a conflict-free state. Inserting i and removing its d active
            // neighbours changes the objective by A*rho*(d-1).
            if(d){
                for(int j:adj[i])if(x[j]){
                    x[j]=0;
                    size--;
                    put(j);
                    for(int v:adj[j])shift(v,-1);
                    avoid=j;
                }
            }
            if(cost[i]!=0)return -1;
            pop(i);
            x[i]=1;
            ++size;
            for(int j:adj[i])shift(j,1);
            if(size>maximum){
                maximum=size;
                std::copy(x.begin(),x.end(),best);
            }
        }
    }
    return maximum;
}
