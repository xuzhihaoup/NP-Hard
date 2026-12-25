// Unit same-value penalties on the learned graph. The kernel has no Sudoku geometry.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

extern "C" int focused(const int *ptr,const int *peers,const int *given,
                       uint64_t seed,int budget,int *out,int *used) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0.,1.);
    int x[81],field[81][9]={},pool[81],energy=0;
    for(int i=0;i<81;++i) x[i]=given[i]<0 ? int(rng()%9) : given[i];
    for(int i=0;i<81;++i){
        for(int e=ptr[i];e<ptr[i+1];++e) ++field[i][x[peers[e]]];
        energy+=field[i][x[i]];
    }
    energy/=2;
    int best=energy;
    std::copy(x,x+81,out);
    *used=0;
    // Anneal in log-space. Keep only candidates with non-zero current local cost.
    for(int step=0;step<budget && best; ++step){
        int count=0;
        for(int i=0;i<81;++i)
            if(given[i]<0 && field[i][x[i]]>0) pool[count++]=i;
        if(!count) break;
        const int i=pool[std::uniform_int_distribution<int>(0,count-1)(rng)];
        const double temp=.40*std::pow(.31/.40,double(step)/budget);
        double weight[9],sum=0.;
        for(int a=0;a<9;++a) {
            weight[a]=std::exp(-field[i][a]/temp);
            sum+=weight[a];
        }
        double r=uniform(rng)*sum;
        int next=0;
        while(next<8 && r>=weight[next]) r-=weight[next++];
        const int old=x[i];
        *used=step+1;
        if(old==next) continue;
        energy+=field[i][next]-field[i][old];
        for(int e=ptr[i];e<ptr[i+1];++e){
            int j=peers[e];
            --field[j][old];
            ++field[j][next];
        }
        x[i]=next;
        if(energy<best){
            best=energy;
            std::copy(x,x+81,out);
        }
    }
    return best;
}
