"""Extreme eigenvalues of XYZ + ZYX for independent n x n GUE matrices.

Writes extremes_n<n>.csv (largest and smallest eigenvalue of each sample).
Needs numpy. Run as: python3 sim.py
"""
import numpy as np

SIZES = {50: 20000, 100: 10000, 200: 5000, 400: 2000}
SEED = 20261224


def gue(n, rng):
    g = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(n)
    return (g + g.conj().T) / 2


def main():
    for n, samples in SIZES.items():
        rng = np.random.default_rng([SEED, n])
        out = np.empty((samples, 2))
        for k in range(samples):
            x, y, z = gue(n, rng), gue(n, rng), gue(n, rng)
            p = x @ y @ z
            ev = np.linalg.eigvalsh(p + p.conj().T)
            out[k] = ev[-1], ev[0]
        np.savetxt("extremes_n%d.csv" % n, out, fmt="%.10f", delimiter=",",
                   header="largest,smallest", comments="")
        print("n=%d done, %d samples" % (n, samples), flush=True)


if __name__ == "__main__":
    main()
