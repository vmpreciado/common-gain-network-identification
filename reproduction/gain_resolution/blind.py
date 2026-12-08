"""Paired raw benchmark replay with unknown weights and a full fitted spectrum at each bin.

Run from the project root with single-threaded BLAS: python -m gain_resolution.blind
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bound_study.model import BINS
from record_only.inference import estimate, simultaneous, spectra_from_samples
from record_only.raw_check import generate_samples
from record_only.simulation import topology


HERE = Path(__file__).resolve().parent


def write_rows(name, rows):
    dest = HERE / name
    temporary = dest.with_suffix(".partial.csv")
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(dest)


def evaluate(job):
    n, instance, rep, weight = job
    graph, marks = topology(n, instance, "uneven", 1, weight)
    i, j = marks[0]
    raw = generate_samples(graph, [197451, n, instance, rep])
    all_bins = np.arange(1, raw["length"] // 2)
    cycles, k = spectra_from_samples(
        raw["outputs"],
        raw["gain_index"],
        raw["keep"],
        raw["cycle_index"],
        all_bins,
        raw["dt"],
        raw["length"],
    )
    days = len(raw["outputs"]) * raw["dt"] / 86400
    del raw["outputs"]
    rows = []
    for bins in (BINS, all_bins):
        freqs = raw["leak"] + 2j * np.pi * bins / (raw["dt"] * raw["length"])
        selected = cycles if len(bins) == len(all_bins) else cycles[:, bins - 1]
        fit = estimate(selected, k, raw["gains"], freqs, raw["leak"])
        sign = fit.wald_sign
        omitted = (sign == 0) & ~np.eye(n, dtype=bool)
        lo, hi, _, _ = simultaneous(fit)
        u = np.max(np.maximum(-lo, hi)[omitted], initial=0)
        rows.append(
            dict(
                n=n,
                instance=instance,
                rep=rep,
                weight=weight,
                days=days,
                bins=len(bins),
                source=int(j + 1),
                target=int(i + 1),
                converged=int(fit.converged),
                estimate=fit.weights[i, j],
                found=int(sign[i, j] > 0),
                marked_absent=int(sign[i, j] == 0),
                false_calls=int(((sign != 0) & (graph == 0)).sum()),
                all_material=int(fit.converged and np.all(sign[graph >= 0.4] > 0)),
                max_missed=np.max(graph[omitted], initial=0),
                approximate_upper=u,
                exact_map=int(fit.converged and np.array_equal(sign, np.sign(graph))),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--sizes", type=int, nargs="+", default=[12, 20, 32])
    args = parser.parse_args()
    jobs = [
        (n, s, r, b)
        for r in range(args.reps)
        for s in range(6)
        for n in args.sizes
        for b in (0.4, 0.0)
    ]
    results = []
    cache = HERE / "blind_trials.csv"
    if cache.exists():
        with cache.open() as file:
            results = list(csv.DictReader(file))
    completed = {
        (int(row["n"]), int(row["instance"]), int(row["rep"]), float(row["weight"]))
        for row in results
        if int(row["bins"]) == 127
    }
    jobs = [job for job in jobs if job not in completed]
    with ProcessPoolExecutor(args.workers) as pool:
        for batch in pool.map(evaluate, jobs, chunksize=1):
            results.extend(batch)
            write_rows("blind_trials.csv", results)
            print(f"{len(results)//2} raw recordings", flush=True)


if __name__ == "__main__":
    main()
