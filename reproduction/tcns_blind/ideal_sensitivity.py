"""Equal-time endpoint comparison and perturbations of the mixed-sign, 11-bin experiment."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
from gain_study.inference import fit_spectra
from gain_study.study import wishart_spectra
from .ideal_scaling import graph_and_input, REPLICATES, SPANS, Z, OFF_DIAGONAL


def run(args):
    trial, span = args
    g, q = graph_and_input(trial)
    fullgains = 0.9 + span / 100 * np.array([-0.5, 0, 0.5])
    k = 512 * (20 // span) ** 2
    rows = []
    for condition in (
        "reference",
        "endpoints",
        "noise30",
        "noise20",
        "leak_low",
        "leak_high",
        "heteroleak",
        "weak",
    ):
        graph = g.copy()
        if condition == "weak":
            graph[graph == 0.4] = 0.2
        gains = fullgains[[0, 2]] if condition == "endpoints" else fullgains
        count = (
            3 * k // 2
            if condition == "endpoints"
            else (4 * k if condition == "weak" else k)
        )
        delta_leak = {
            "leak_low": -0.06,
            "leak_high": 0.06,
            "heteroleak": np.array([-0.06, 0, 0.06]),
        }.get(condition, 0.0)
        m = (
            Z[:, None, None, None] * np.eye(3)
            + np.eye(3) * delta_leak
            - gains[None, :, None, None] * graph
        )
        h = np.linalg.inv(m)
        pop = h @ q[:, None] @ h.conj().swapaxes(-1, -2)
        if condition in ("noise30", "noise20"):
            # Spatially white additive sensor PSD, constant across gains AND frequency.
            ratio = 0.001 if condition == "noise30" else 0.01
            ref = pop[0, 1].trace().real / 3
            pop += ratio * ref * np.eye(3)
        rng = np.random.default_rng([20261208, trial, 512, span])
        s = wishart_spectra(np.linalg.cholesky(pop), count, rng)
        fit = fit_spectra(s, np.full(len(gains), count), gains, Z, stability_limit=1.2)
        cutoff = 0.1 if condition == "weak" else 0.2
        signed = np.where(abs(fit.weights) > cutoff, np.sign(fit.weights), 0.0)
        rows.append(
            dict(
                trial=trial,
                span=span,
                condition=condition,
                count_per_gain=count,
                total_vectors_per_bin=count * len(gains),
                converged=int(fit.converged),
                exact=int(fit.converged and np.array_equal(signed, np.sign(graph))),
                false_edge=int(
                    fit.converged and np.any(signed[OFF_DIAGONAL & (graph == 0)] != 0)
                ),
                rmse=np.sqrt(
                    np.mean((fit.weights[OFF_DIAGONAL] - graph[OFF_DIAGONAL]) ** 2)
                ),
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    with ProcessPoolExecutor(options.workers) as pool:
        rows = [
            r
            for cell in pool.map(run, product(range(REPLICATES), SPANS), chunksize=4)
            for r in cell
        ]
    with options.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
