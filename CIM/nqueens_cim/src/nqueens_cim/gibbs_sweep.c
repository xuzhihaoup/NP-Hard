/* One random-permutation sweep, with NumPy supplying the order and uniforms.
 * The state and field rows are independent across chains. */
#include <math.h>
#include <stdint.h>

void gibbs_sweep(int chains, int bits, double temperature,
                 int8_t *states, double *fields, const double *coupling,
                 const int64_t *order, const double *uniforms) {
    for (int chain = 0; chain < chains; ++chain) {
        int start = chain * bits;
        for (int pos = 0; pos < bits; ++pos) {
            int cell = order[start + pos];
            int index = start + cell;
            double z = fields[index] / temperature;
            double p = 1.0 / (1.0 + exp(fmax(-60.0, fmin(60.0, z))));
            int next = uniforms[pos * chains + chain] < p;
            int change = next - states[index];
            if (!change) continue;
            states[index] = next;
            for (int j = 0; j < bits; ++j) {
                fields[start + j] += change * coupling[cell * bits + j];
            }
        }
    }
}
