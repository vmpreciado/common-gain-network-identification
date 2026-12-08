"""Retry abstaining one-bin fits from a regularized three-gain population inverse."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import lstsq

from bound_study.model import Z, efficient_information
from gain_study.inference import fit_spectra, adjoint
from record_only.simulation import topology
from validate_reconstruction import LEAK
from .analysis import Cell, graph_metrics, matched, thresholds
from .experiment import FAMILIES, SPLITS
from .recordings import simulate


def initial_graph(spectra, gains, z):
    n = len(spectra[0])
    precision = np.linalg.inv(spectra)
    coef = np.linalg.solve(
        np.vander(gains, 3, increasing=True), precision.reshape(3, -1)
    )
    p = coef[0].reshape(n, n) / abs(z) ** 2
    eig, vec = np.linalg.eigh((p + adjoint(p)) / 2)
    floor = 0.05 * np.median(np.linalg.eigvalsh(precision[1])) / abs(z) ** 2
    u = np.conj(z) * (vec * np.maximum(eig, floor)) @ adjoint(vec)
    identity = np.eye(n)
    off = ~identity.astype(bool)
    i, j = np.where(off)
    column = u[:, i].T[:, :, None] * identity[j, None, :]
    h = column + adjoint(column)
    upper = np.triu_indices(n, k=1)

    def pack(a):
        b = a[..., upper[0], upper[1]]
        return np.concatenate(
            (
                a.diagonal(axis1=-2, axis2=-1).real,
                np.sqrt(2) * b.real,
                np.sqrt(2) * b.imag,
            ),
            axis=-1,
        )

    g = np.zeros((n, n))
    g[off] = lstsq(
        pack(h).T, pack(-coef[1].reshape(n, n)), cond=1e-8, lapack_driver="gelsy"
    )[0]
    abscissa = np.max(np.linalg.eigvals(g).real)
    scale = max(
        1.0,
        max(gains) * abscissa / (0.95 * LEAK),
        max(gains) * np.linalg.norm(g, 2) / (2 * LEAK),
    )
    return g / scale, bool(eig[0] <= 0)


def score(spectrum, k, gains, initial):
    n = spectrum.shape[-1]
    off = ~np.eye(n, dtype=bool)
    try:
        fit = fit_spectra(
            spectrum,
            np.full(3, k),
            gains,
            Z[:1],
            stability_limit=LEAK,
            information_fn=efficient_information,
            start_graph=initial,
        )
        if fit.converged and np.all(fit.standard_errors[off] > 0):
            out = np.zeros((n, n))
            out[off] = fit.weights[off] / fit.standard_errors[off]
            if np.isfinite(out).all():
                return out.astype(np.float32), True
    except (np.linalg.LinAlgError, FloatingPointError):
        pass
    return np.zeros((n, n), dtype=np.float32), False


def trial(job, reference):
    family, seed = job
    n = 32
    g, marked = topology(n, seed, family, 1, 0.4)
    gains = np.array([0.8, 0.9, 1.0])
    baseline = None
    if reference:
        with np.load(reference / f"n32_{family}_{seed}_s20.npz") as saved:
            baseline = saved["scores"][-1, 1], bool(saved["converged"][-1, 1])
    start_positive = None
    if baseline is None or not baseline[1]:
        spec, k = simulate(g, gains, 1, [6251207, n, FAMILIES.index(family), seed, 20])[
            -1
        ]
        if baseline is None:
            baseline = score(spec[:1], k, gains, None)
        final = baseline
        if not baseline[1]:
            start, indefinite = initial_graph(spec[0], gains, Z[0])
            start_positive = not indefinite
            final = score(spec[:1], k, gains, start)
    else:
        final = baseline
    z, ok = final
    off = ~np.eye(n, dtype=bool)
    null = np.sort(abs(z[off & (g == 0)]))
    cell = (
        null,
        np.sort(z[g == 0.4]),
        null[-1],
        np.min(z[g > 0]),
        z[tuple(marked[0])],
        ok,
    )
    return cell, baseline[1], start_positive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--reference", type=Path, help="Optional archived zero-start fit directory"
    )
    parser.add_argument("--output", type=Path, default=Path("one_bin_restart.csv"))
    args = parser.parse_args()
    rows = []
    for split, ids in SPLITS.items():
        with ProcessPoolExecutor(args.workers) as pool:
            result = list(
                pool.map(
                    partial(trial, reference=args.reference), product(FAMILIES, ids)
                )
            )
        cell = Cell(*[np.stack(x) for x in zip(*(trial[0] for trial in result))])
        if split == "calibration":
            cut = thresholds(cell, 32)[0]
        metrics = graph_metrics(cell, cut)
        roc, risk = matched(cell, np.ones((1, len(result)), int), True)
        rows.append(
            dict(
                split=split,
                graphs=len(result),
                zero_converged=sum(r[1] for r in result),
                final_converged=cell.converged.sum(),
                indefinite_starts=sum(r[2] is False for r in result),
                cutoff=cut,
                exact=metrics["exact"].sum(),
                false_edge=metrics["fwer"].sum(),
                roc_exact=roc[0],
                roc_risk=risk[0],
            )
        )
    with args.output.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)
    print(rows)


if __name__ == "__main__":
    main()
