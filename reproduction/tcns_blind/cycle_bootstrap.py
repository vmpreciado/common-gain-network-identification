"""Circular moving-block bootstrap of fitted weights. Each block contains three nine-dwell cycles."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
from bound_study.model import Z, efficient_information
from gain_study.inference import fit_spectra
from record_only.simulation import topology
from validate_reconstruction import LEAK
from .experiment import FAMILIES
from .recordings import simulate, offsets


def run(job):
    family, seed, condition = job
    n = 12
    B = 199
    length = 3
    g, _ = topology(n, seed, family, 1, 0.4)
    gains = np.array([0.8, 0.9, 1.0])
    ncycles, dwell = offsets(n)
    cycles = int(ncycles[-1])
    sums = np.empty((cycles, len(Z), 3, n, n), complex)
    s, k = simulate(
        g,
        gains,
        1,
        [6251207, n, FAMILIES.index(family), seed, 20],
        drift=0.06 if condition == "fixed" else 0,
        cycle_grams=sums,
    )[-1]
    np.testing.assert_allclose(sums.sum(0) / k, s, rtol=1e-12, atol=1e-13)

    def estimate(values):
        return fit_spectra(
            values,
            np.full(3, k),
            gains,
            Z,
            stability_limit=LEAK,
            information_fn=efficient_information,
        )

    center = estimate(s)
    rng = np.random.default_rng([20261208, seed, FAMILIES.index(family)])
    draws = []
    for _ in range(B):
        starts = rng.integers(cycles, size=(cycles + length - 1) // length)
        ix = ((starts[:, None] + np.arange(length)) % cycles).ravel()[:cycles]
        weights = np.bincount(ix, minlength=cycles) / k
        fit = estimate(np.einsum("b,bfrij->frij", weights, sums, optimize=True))
        if fit.converged:
            draws.append(fit.weights)
    if len(draws) < 2:
        raise ArithmeticError("Insufficient successful bootstrap replicates")
    se = np.std(draws, axis=0, ddof=1)
    off = ~np.eye(n, dtype=bool)
    return dict(
        family=family,
        seed=seed,
        scenario=condition,
        span=20,
        cycles=cycles,
        block_length=length,
        replicates=B,
        usable=len(draws),
        fit_converged=int(center.converged),
        median_ratio=np.median(se[off] / center.standard_errors[off]),
        median_bootstrap_se=np.median(se[off]),
        median_fisher_se=np.median(center.standard_errors[off]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    opt = parser.parse_args()
    with ProcessPoolExecutor(opt.workers) as pool:
        rows = list(
            pool.map(run, product(FAMILIES, range(61000, 61004), ("constant", "fixed")))
        )
    with opt.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
