"""Frozen and matched cutoffs for shorter 12-node budgets at constant and span-scaled forcing drift."""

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
from .analysis import Cell, graph_metrics, matched, thresholds
from .experiment import FAMILIES, SPLITS, SPANS
from .recordings import simulate


def run(job):
    family, seed, span, scenario = job
    n = 12
    g, designated = topology(n, seed, family, 1, 0.4)
    levels = 0.9 + span / 100 * np.array([-0.5, 0, 0.5])
    draws = [6251207, n, FAMILIES.index(family), seed, span]
    rate = 0.0 if scenario == "constant" else 0.06 * span / 20
    out = []
    for spectrum, k in simulate(g, levels, (20 // span) ** 2, draws, drift=rate):
        fit = fit_spectra(
            spectrum,
            np.full(3, k),
            levels,
            Z,
            stability_limit=LEAK,
            information_fn=efficient_information,
        )
        score = np.zeros_like(g)
        off = ~np.eye(n, dtype=bool)
        good = fit.converged and np.all(fit.standard_errors[off] > 0)
        if good:
            score[off] = fit.weights[off] / fit.standard_errors[off]
            good = np.isfinite(score).all()
        if not good:
            score.fill(0)
        score = score.astype(np.float32)
        absent = np.sort(abs(score[off & (g == 0)]))
        out.append(
            (
                absent,
                np.sort(score[g == 0.4]),
                absent[-1],
                np.min(score[g > 0]),
                score[tuple(designated[0])],
                bool(good),
            )
        )
    return (family, seed, span, scenario), out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("prefix_controls.csv"))
    args = parser.parse_args()
    cutoffs, rows = {}, []
    for split, ids in SPLITS.items():
        jobs = product(FAMILIES, ids, SPANS, ("constant", "scaled"))
        with ProcessPoolExecutor(args.workers) as pool:
            records = dict(pool.map(run, jobs))
        for span, scenario, budget in product(SPANS, ("constant", "scaled"), range(3)):
            values = [
                records[f, i, span, scenario][budget] for f, i in product(FAMILIES, ids)
            ]
            cell = Cell(*[np.stack(part) for part in zip(*values)])
            key = (span, scenario, budget)
            if split == "calibration":
                cutoffs[key] = thresholds(cell, 12)[0]
                continue
            cutoff = cutoffs[key]
            metrics = graph_metrics(cell, cutoff)
            roc, risk = matched(cell, np.ones((1, len(values)), int), True)
            rows.append(
                dict(
                    n=12,
                    span=span,
                    scenario=scenario,
                    budget=budget,
                    cutoff=cutoff,
                    converged=cell.converged.sum(),
                    frozen_exact=metrics["exact"].sum(),
                    frozen_false=metrics["fwer"].sum(),
                    matched_exact=roc[0],
                    matched_risk=risk[0],
                )
            )
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "held-out operating points")


if __name__ == "__main__":
    main()
