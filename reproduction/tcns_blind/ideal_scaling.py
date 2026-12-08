"""Blind signed recovery in the stationary independent-vector experiment of Theorem 3.

Run from reproduction/ with python -m tcns_blind.ideal_scaling.
The design is fixed across all runs. No graph or input template reaches the optimizer.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from gain_study.inference import fit_spectra, output_spectra
from gain_study.study import wishart_spectra


REPLICATES = 160
BASE_COUNTS = (32, 128, 512)
SPANS = (20, 10, 5)
Z = 1.2 + 1j * np.linspace(0.36, 2.36, 11)
OFF_DIAGONAL = ~np.eye(3, dtype=bool)


def graph_and_input(trial):
    rng = np.random.default_rng([20261208, trial])
    graph = np.array([[0, 0, 0.40], [0.60, 0, 0], [0, -0.40, 0]], dtype=float)
    perm = rng.permutation(3)
    graph = graph[np.ix_(perm, perm)]
    if rng.integers(2):
        graph = graph.T
    phases = np.exp(-1j * Z.imag[:, None] * rng.uniform(0, 1.5, (1, 3)))
    noise = 0.65 * np.eye(3) + 0.35 * phases[:, :, None] * phases[:, None, :].conj()
    return graph, noise


def run_trial(args):
    trial, base, span = args
    graph, noise = graph_and_input(trial)
    levels = 0.90 + (span / 100) * np.array([-0.5, 0, 0.5])
    count = base * (20 // span) ** 2
    rng = np.random.default_rng([20261208, trial, base, span])
    root = np.linalg.cholesky(output_spectra(graph, levels, Z, noise))
    observed = wishart_spectra(root, count, rng)
    fit = fit_spectra(observed, np.full(3, count), levels, Z, stability_limit=1.2)
    signed = np.where(np.abs(fit.weights) > 0.20, np.sign(fit.weights), 0)
    exact = fit.converged and np.array_equal(signed, np.sign(graph))
    error = np.sqrt(np.mean((fit.weights[OFF_DIAGONAL] - graph[OFF_DIAGONAL]) ** 2))
    return dict(
        trial=trial,
        base_count=base,
        span=span,
        vectors_per_gain_frequency=count,
        converged=int(fit.converged),
        exact=int(exact),
        rmse=float(error),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("ideal_scaling.csv"))
    options = parser.parse_args()
    jobs = product(range(REPLICATES), BASE_COUNTS, SPANS)
    with ProcessPoolExecutor(options.workers) as pool:
        results = list(pool.map(run_trial, jobs, chunksize=5))
    with options.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    for base, span in product(BASE_COUNTS, SPANS):
        cell = [r for r in results if r["base_count"] == base and r["span"] == span]
        print(
            base,
            span,
            sum(r["exact"] for r in cell),
            sum(r["converged"] for r in cell),
            round(float(np.median([r["rmse"] for r in cell])), 4),
        )


if __name__ == "__main__":
    main()
