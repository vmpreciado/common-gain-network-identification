"""Secondary experiment on six distinct bins for a three-node mixed-sign network."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from gain_study.inference import fit_spectra, output_spectra
from gain_study.study import wishart_spectra
from .ideal_scaling import graph_and_input, OFF_DIAGONAL, REPLICATES, SPANS, Z


def run(job):
    trial, span, settings = job
    graph, noise = graph_and_input(trial)
    z = Z[::2]
    gains = 0.9 + (span / 200) * np.linspace(-1, 1, settings)
    total = 1536 * (20 // span) ** 2
    count = total // settings
    roots = np.linalg.cholesky(output_spectra(graph, gains, z, noise[::2]))
    rng = np.random.default_rng([20261208, 6, trial, span, settings])
    observed = wishart_spectra(roots, count, rng)
    fit = fit_spectra(observed, np.full(settings, count), gains, z, stability_limit=1.2)
    signs = np.where(np.abs(fit.weights) > 0.2, np.sign(fit.weights), 0)
    return dict(
        trial=trial,
        span=span,
        settings=settings,
        bins=len(z),
        count=count,
        converged=int(fit.converged),
        exact=int(fit.converged and np.array_equal(signs, np.sign(graph))),
        false_edge=int(fit.converged and np.any(signs[OFF_DIAGONAL & (graph == 0)])),
        rmse=float(
            np.sqrt(np.mean((fit.weights[OFF_DIAGONAL] - graph[OFF_DIAGONAL]) ** 2))
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    jobs = product(range(REPLICATES), SPANS, (2, 3))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run, jobs, chunksize=8))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for settings, span in product((2, 3), SPANS):
        group = [r for r in rows if r["settings"] == settings and r["span"] == span]
        print(
            settings,
            span,
            sum(r["exact"] for r in group),
            sum(r["false_edge"] for r in group),
            sum(r["converged"] for r in group),
            round(float(np.median([r["rmse"] for r in group])), 5),
        )
