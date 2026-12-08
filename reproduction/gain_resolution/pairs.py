"""Calibrated binary benchmark. Outputs and gains are observed; the two candidate models are supplied."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.linalg import (
    cholesky,
    eigh,
    expm,
    qr,
    solve_continuous_lyapunov,
    solve_triangular,
)
from scipy.optimize import minimize_scalar

from bound_study.design import power_profile, sequence
from bound_study.model import HIGH, LOW, WINDOW
from gain_study.recordings import common_filter
from record_only.simulation import CALENDAR, topology
from validate_reconstruction import LEAK, NOISE_RATE, OMEGA
from .blind import write_rows


SAMPLES = 16
SPACING = 4.0
CENTER = 0.9
BLOCKS = int(WINDOW / (SAMPLES * SPACING))
CHANNELS = 12


def configure(spacing):
    global SAMPLES, SPACING, BLOCKS, CHANNELS
    SPACING = float(spacing)
    SAMPLES = int(WINDOW / SPACING)
    CHANNELS = 3 * SAMPLES // 4
    BLOCKS = int(WINDOW / (SAMPLES * SPACING))


def state_model(graph, gain, reference=None):
    """Linear generator and separate private and common diffusion covariances."""
    n = len(graph)
    d = 2 * n + 2 + (n if reference is not None else 0)
    f = np.zeros((d, d))
    f[:n, :n] = gain * graph - LEAK * np.eye(n)
    direct, slow = common_filter(n)
    f[:n, n : 2 * n] = np.sqrt(0.65) * np.eye(n)
    f[:n, 2 * n] = np.sqrt(0.35) * direct
    f[:n, 2 * n + 1] = np.sqrt(0.35) * slow
    f[n : 2 * n + 1, n : 2 * n + 1] = -NOISE_RATE * np.eye(n + 1)
    f[2 * n + 1, 2 * n : 2 * n + 2] = [OMEGA, -OMEGA]
    if reference is not None:
        start = 2 * n + 2
        f[start:, start:] = CENTER * reference - LEAK * np.eye(n)
        f[start:, n:start] = f[:n, n:start]
        f[:n, start:] = CENTER * (reference - graph)
    private, shared = np.zeros_like(f), np.zeros_like(f)
    private[n : 2 * n, n : 2 * n] = (NOISE_RATE**2 + OMEGA**2) * np.eye(n)
    shared[2 * n, 2 * n] = NOISE_RATE**2 + OMEGA**2
    return f, private, shared


def output_block(graph, gain, reference=None):
    f, private, shared = state_model(graph, gain, reference)
    n = len(graph)
    step = expm(SPACING * f)
    taps = [np.eye(len(f))[:n]]
    for _ in range(1, SAMPLES):
        taps.append(taps[-1] @ step)
    covariance = []
    for p in (LOW, HIGH):
        stationary = solve_continuous_lyapunov(f, -(private + p * shared))
        lags = [tap @ stationary[:, :n] for tap in taps]
        full = np.block(
            [
                [lags[i - j] if i >= j else lags[j - i].T for j in range(SAMPLES)]
                for i in range(SAMPLES)
            ]
        )
        covariance.append((full + full.T) / 2)
    return np.concatenate(taps), covariance


@dataclass
class Contrast:
    cov: np.ndarray  # world, power endpoint, output coordinate, output coordinate
    weights: np.ndarray
    center: float
    directions: np.ndarray
    leakage: float

    def eigenvalues(self, world, power):
        a, b = self.cov[world]
        C = a + ((power - LOW) / (HIGH - LOW)) * (b - a)
        root = cholesky(C, lower=True)
        return np.linalg.eigvalsh(root.T @ self.weights @ root)


def design(absent, present, gain, matched):
    left, cov0 = output_block(absent, gain, present if matched else None)
    right, cov1 = output_block(present, gain)
    both = np.column_stack([left, right])
    orthogonal, _, _ = qr(both, mode="full", pivoting=True)
    # Discard the full column count even when the two observability spaces overlap.
    basis = orthogonal[:, both.shape[1] :]
    cov = np.array([[basis.T @ c @ basis for c in pair] for pair in (cov0, cov1)])
    unit = cholesky(cov.mean(axis=(0, 1)), lower=True)
    diff = cov[1].mean(0) - cov[0].mean(0)
    tmp = solve_triangular(unit, diff, lower=True)
    diff = solve_triangular(unit, tmp.T, lower=True).T
    values, vec = eigh((diff + diff.T) / 2)
    keep = np.argsort(abs(values))[-CHANNELS:]
    projection = solve_triangular(unit.T, vec[:, keep])
    cov = projection.T @ cov @ projection
    dirs = basis @ projection
    nominal = cov.mean(axis=1)
    diff = nominal[1] - nominal[0]
    slopes = (cov[:, 1] - cov[:, 0]) / (HIGH - LOW)
    nuisance = slopes.reshape(2, -1).T
    fit = np.linalg.lstsq(nuisance, diff.ravel(), rcond=1e-10)[0]
    J = diff - np.einsum("h,hij->ij", fit, slopes)
    J = (J + J.T) / 2
    if np.linalg.norm(J) < 1e-8:
        J[:] = 0.0
    center = np.sum(J * nominal.mean(0))
    leakage = np.max(abs(dirs.T @ both))
    if leakage > 1e-9:
        raise ArithmeticError("Boundary state did not cancel")
    return Contrast(cov, J, center, dirs, leakage)


def chernoff(endpoints, centers, counts, world):
    sign = 1 if world == 0 else -1
    spectrum = sign * endpoints
    positive = max(spectrum.max(), 1e-9)

    def log_bound(t):
        log_mgf = -sign * t * centers[:, None] - 0.5 * np.log1p(-2 * t * spectrum).sum(
            -1
        )
        return counts @ np.max(log_mgf, axis=1)

    # Every feasible t is an upper bound. Taking zero also permits abstention.
    ans = minimize_scalar(
        log_bound,
        bounds=(0.0, 0.499 / positive),
        method="bounded",
        options={"xatol": 1e-11},
    )
    return max(0.0, -min(log_bound(0.0), log_bound(ans.x)))


def evaluate(job):
    n, family, seed, matched, span, reps = job
    present, marked = topology(n, seed, family, 1, 0.4)
    i, j = marked[0]
    absent = present.copy()
    absent[i, j] = 0
    total, dwell = CALENDAR[n]
    commands, _, keep = sequence(total, dwell, 2)
    power = power_profile("aligned", commands, keep, total, dwell, 0.06)
    levels = CENTER + np.array([-0.5, 0.0, 0.5]) * span
    rng = np.random.default_rng(
        [217049, n, int(family == "uneven"), seed, int(matched), round(100 * span)]
    )
    score = np.zeros((2, reps))
    centers, counts_r, endpoints = [], [], []
    leakage = 0.0
    for r, gain in enumerate(levels):
        d = design(absent, present, gain, matched)
        leakage = max(leakage, d.leakage)
        p, counts = np.unique(power[keep & (commands == r)], return_counts=True)
        counts *= BLOCKS
        counts_r.append(counts.sum())
        centers.append(d.center)
        endpoints.append([[d.eigenvalues(h, v) for v in (LOW, HIGH)] for h in (0, 1)])
        for h in range(2):
            score[h] -= counts.sum() * d.center
            for val, count in zip(p, counts):
                eig = d.eigenvalues(h, val)
                score[h] += eig @ rng.chisquare(count, size=(len(eig), reps))
    ends = np.asarray(endpoints)
    costs = [
        chernoff(ends[:, h], np.asarray(centers), np.asarray(counts_r), h)
        for h in (0, 1)
    ]
    cost = min(costs)
    cycles = len(commands) // (9 * dwell)
    needed = np.ceil(np.log(10) / (cost / cycles)) if cost > 0 else np.inf
    return dict(
        n=n,
        family=family,
        instance=seed,
        matched=int(matched),
        span=span,
        source=int(j + 1),
        target=int(i + 1),
        days=len(commands) * WINDOW / 86400,
        blocks=int(keep.sum() * BLOCKS),
        log_cost=cost,
        each_error_bound=np.exp(-cost),
        required_days=needed * 9 * dwell * WINDOW / 86400,
        replicates=reps,
        false_positive=int((score[0] >= 0).sum()),
        false_negative=int((score[1] < 0).sum()),
        max_initial_leak=leakage,
        log_cost_null=costs[0],
        log_cost_edge=costs[1],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--reps", type=int, default=512)
    parser.add_argument(
        "--finer",
        action="store_true",
        help="Use 32 two-second samples per 64-second block",
    )
    parser.add_argument(
        "--hard",
        action="store_true",
        help="One-second reanalysis of pairs whose two-second risk bound exceeded 10%",
    )
    args = parser.parse_args()
    jobs = [
        (n, f, s, m, 0.2, args.reps)
        for n in (12, 20, 32)
        for f in ("regular", "uneven")
        for s in range(6)
        for m in (False, True)
    ]
    jobs.extend(
        (n, "uneven", 0, True, span, args.reps)
        for n in (12, 20, 32)
        for span in (0.05, 0.10, 0.40)
    )
    if args.hard:
        import csv
        from .blind import HERE

        with (HERE / "pair_finer.csv").open() as file:
            rows = list(csv.DictReader(file))
        jobs = [
            (int(r["n"]), r["family"], int(r["instance"]), True, 0.2, args.reps)
            for r in rows
            if int(r["matched"])
            and float(r["span"]) == 0.2
            and float(r["each_error_bound"]) > 0.1
        ]
    spacing = 1 if args.hard else 2 if args.finer else 4
    with ProcessPoolExecutor(
        args.workers, initializer=configure, initargs=(spacing,)
    ) as pool:
        rows = list(pool.map(evaluate, jobs, chunksize=2))
    filename = (
        "pair_hard.csv"
        if args.hard
        else "pair_finer.csv" if args.finer else "pair_trials.csv"
    )
    write_rows(filename, rows)


if __name__ == "__main__":
    main()
