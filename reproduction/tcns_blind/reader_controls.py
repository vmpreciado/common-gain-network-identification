"""Stationary prefix performance and simulation-calibrated spectral lack of fit.

The recorded rows contain only output-based scores and post-fit evaluation summaries.
Use --mode prefixes for the stationary 20/32 node experiments and --mode diagnostics
for an independent larger 12-node test panel and stationary-to-drift calibration.
"""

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
from .experiment import FAMILIES, SPANS, SPLITS
from .recordings import simulate


def log_gap(spectrum, graph, gains):
    m = Z[:, None, None, None] * np.eye(len(graph)) - gains[None, :, None, None] * graph
    q = (m @ spectrum @ m.conj().swapaxes(-1, -2)).mean(axis=1)
    saturated = np.linalg.slogdet(spectrum)[1]
    return float(
        np.sum(
            np.linalg.slogdet(q)[1]
            - (2 * np.linalg.slogdet(m)[1] + saturated).mean(axis=1)
        )
    )


def run(job):
    n, family, seed, span, scenario, prefixes = job
    g, _ = topology(n, seed, family, 1, 0.4)
    gains = 0.9 + span / 100 * np.array([-0.5, 0, 0.5])
    draws = [6251207, n, FAMILIES.index(family), seed, span]
    rate = {
        "constant": 0.0,
        "fixed": 0.06,
        "scaled": 0.06 * span / 20,
        "rate015": 0.015,
        "rate030": 0.030,
        "external": 0.06,
        "external_random": 0.06,
    }[scenario]
    observed = simulate(
        g,
        gains,
        (20 // span) ** 2,
        draws,
        drift=rate,
        last_prefix=prefixes[-1],
        power_kind="external" if scenario.startswith("external") else "aligned",
        randomize_order=scenario == "external_random",
    )
    off = ~np.eye(n, dtype=bool)
    rows = []
    for prefix in prefixes:
        s, k = observed[prefix]
        fit = fit_spectra(
            s,
            np.full(3, k),
            gains,
            Z,
            stability_limit=LEAK,
            information_fn=efficient_information,
        )
        z = np.zeros_like(g)
        ok = fit.converged and np.all(fit.standard_errors[off] > 0)
        if ok:
            z[off] = fit.weights[off] / fit.standard_errors[off]
            ok = np.isfinite(z).all()
        if not ok:
            z.fill(0)
        z = z.astype(np.float32)
        rows.append(
            dict(
                n=n,
                family=family,
                seed=seed,
                span=span,
                scenario=scenario,
                budget=prefix,
                k=k,
                converged=int(ok),
                max_null=float(max(abs(z[off & (g == 0)]))),
                min_true=float(min(z[g > 0])),
                gap=log_gap(s, fit.weights, gains),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=["prefixes", "diagnostics", "sweep"], required=True
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.mode == "prefixes":
        jobs = product(
            (20, 32),
            FAMILIES,
            (*SPLITS["calibration"], *SPLITS["evaluation"]),
            SPANS,
            ("constant",),
            [(0, 1)],
        )
    elif options.mode == "sweep":
        ids = (*SPLITS["calibration"], *SPLITS["evaluation"])
        conditions = (
            (20, "rate015"),
            (20, "rate030"),
            (10, "rate015"),
            (5, "rate030"),
            (10, "external"),
            (5, "external"),
            (10, "external_random"),
            (5, "external_random"),
        )
        jobs = (
            (12, f, i, s, sc, (2,))
            for f, i, (s, sc) in product(FAMILIES, ids, conditions)
        )
    else:
        # Calibrate solely on stationary graphs. Evaluate both histories on new graph IDs.
        calibration = product(
            [12], FAMILIES, SPLITS["calibration"], SPANS, ["constant"], [(2,)]
        )
        held = product(
            [12], FAMILIES, range(71000, 71080), SPANS, ("constant", "fixed"), [(2,)]
        )
        from itertools import chain

        jobs = chain(calibration, held)
    with options.output.with_suffix(".partial").open("w", newline="") as stream:
        with ProcessPoolExecutor(options.workers) as pool:
            writer = None
            for result in pool.map(run, jobs, chunksize=1):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=result[0])
                    writer.writeheader()
                writer.writerows(result)
    options.output.with_suffix(".partial").replace(options.output)


if __name__ == "__main__":
    main()
