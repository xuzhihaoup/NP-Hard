"""Brute force sanity check for the offline reference generator."""

import numpy as np
from instances import exact_labels, er
from band import optima

rng = np.random.default_rng(9384)
for n in (5, 8, 12, 14):
    for w in (1, 3, 5, 7, 9):
        for p in (0.0, 0.18, 0.51, 0.89, 1.0):
            a = er(n, p, rng)
            a = np.triu(np.tril(a, w), -w)
            for dense in (False, True):
                g = (1 - a - np.eye(n, dtype=np.uint8)) if dense else a
                ref = exact_labels(g, rng)[1]
                test = optima(a, w, dense)
                assert test == ref, (n, w, p, dense, test, ref)
print("200 exact checks passed")
