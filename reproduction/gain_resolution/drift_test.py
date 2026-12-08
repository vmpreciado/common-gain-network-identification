"""A pooled quadratic score for center-matched pairs using the actual interleaving and drift limit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from scipy.optimize import minimize_scalar

from bound_study.design import power_profile, sequence
from bound_study.model import HIGH, LOW, WINDOW
from record_only.simulation import CALENDAR, topology
from . import pairs
from .blind import HERE, write_rows
from .replay import read_rows


def cost(designs, commands, keep, dwell, world, *, use_slope=True):
    sign = 1 if world == 0 else -1
    spectrum = sign * np.array(
        [[d.eigenvalues(world, p) for p in (LOW, HIGH)] for d in designs]
    )
    centers = np.array([d.center for d in designs])
    cycles = len(commands) // (9 * dwell)
    k = int(keep.sum()) // 3
    roles, valid = commands[: 9 * dwell], keep[: 9 * dwell]

    def objective(t):
        lm = -sign * t * centers[:, None] - 0.5 * np.log1p(-2 * t * spectrum).sum(-1)
        box = k * lm.max(axis=1).sum()
        if not use_slope:
            return box
        slopes = (lm[:, 1] - lm[:, 0]) / (HIGH - LOW)
        centered = slopes - slopes.mean()
        cumulative = np.cumsum(centered[roles] * valid)
        # Each complete cycle has zero total centered weight. Summation by parts
        # leaves only bounded increments of the unknown common power.
        correction = cycles * (0.06 * WINDOW / 3600) * abs(cumulative[:-1]).sum()
        bounded_drift = (
            k * (lm.mean(axis=1).sum() + (HIGH - LOW) / 2 * abs(slopes.sum()))
            + correction
        )
        return min(box, bounded_drift)

    limit = 0.499 / max(spectrum.max(), 1e-9)
    optimum = minimize_scalar(
        objective, bounds=(0.0, limit), method="bounded", options={"xatol": 1e-11}
    )
    return max(0.0, -min(objective(0.0), objective(optimum.x)))


def choose_score(absent, present, span, cmd, keep, dwell):
    """Choose the pooled score from the two model templates and the planned schedule."""
    levels = pairs.CENTER + np.array([-0.5, 0.0, 0.5]) * span
    base = [pairs.design(absent, present, a, True) for a in levels]
    C = np.array([d.cov for d in base])
    mean = C.mean(axis=2)
    diff = mean[:, 1] - mean[:, 0]
    B = (C[:, :, 1] - C[:, :, 0]) / (HIGH - LOW)
    nuisance = B.swapaxes(0, 1).reshape(2, -1).T
    removed = (
        nuisance @ np.linalg.lstsq(nuisance, diff.ravel(), rcond=1e-10)[0]
    ).reshape(diff.shape)
    options = []
    for frac in (0.0, 0.5, 1.0):
        J = diff - frac * removed
        ds = [
            replace(d, weights=w, center=np.sum(w * A.mean(0)))
            for w, d, A in zip(J, base, mean)
        ]
        costs = [cost(ds, cmd, keep, dwell, h) for h in (0, 1)]
        options.append((min(costs), frac, ds, costs))
    return max(options, key=lambda item: item[0])


def evaluate(job):
    n, family, instance, span = job
    total, dwell = CALENDAR[n]
    cmd, _, keep = sequence(total, dwell, 2)
    ps = power_profile("aligned", cmd, keep, total, dwell, 0.06)
    present, mark = topology(n, instance, family, 1, 0.4)
    i, j = mark[0]
    absent = present.copy()
    absent[i, j] = 0.0
    best, frac, ds, costs = choose_score(absent, present, span, cmd, keep, dwell)
    box_cost = min(cost(ds, cmd, keep, dwell, h, use_slope=False) for h in (0, 1))
    grouped = np.tile(np.repeat(np.arange(3), 3 * dwell), len(cmd) // (9 * dwell))
    grouped_cost = min(cost(ds, grouped, keep, dwell, h) for h in (0, 1))
    rng = np.random.default_rng([371804, n, int(family == "uneven"), instance])
    reps = 512
    scores = np.zeros((2, reps))
    for r, d in enumerate(ds):
        powers, counts = np.unique(ps[keep & (cmd == r)], return_counts=True)
        for h in (0, 1):
            scores[h] -= counts.sum() * d.center
            for power, count in zip(powers, counts):
                eig = d.eigenvalues(h, power)
                scores[h] += eig @ rng.chisquare(count, size=(len(eig), reps))
    cycles = len(cmd) // (9 * dwell)
    required = np.ceil(np.log(10) / (best / cycles)) if best else np.inf
    return dict(
        n=n,
        family=family,
        instance=instance,
        matched=1,
        span=span,
        source=int(j + 1),
        target=int(i + 1),
        days=len(cmd) * WINDOW / 86400,
        blocks=int(keep.sum()),
        log_cost=best,
        each_error_bound=np.exp(-best),
        required_days=required * 9 * dwell * WINDOW / 86400,
        replicates=reps,
        false_positive=int((scores[0] >= 0).sum()),
        false_negative=int((scores[1] < 0).sum()),
        max_initial_leak=max(d.leakage for d in ds),
        log_cost_null=costs[0],
        log_cost_edge=costs[1],
        projected_fraction=frac,
        box_each_error_bound=np.exp(-box_cost),
        grouped_each_error_bound=np.exp(-grouped_cost),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel",
        action="store_true",
        help="Apply one two-second design to every pair and gain span",
    )
    args = parser.parse_args()
    if args.panel:
        jobs = [
            (n, f, s, 0.2)
            for n in (12, 20, 32)
            for f in ("regular", "uneven")
            for s in range(6)
        ]
        jobs.extend((n, "uneven", 0, d) for n in (12, 20, 32) for d in (0.4, 0.1, 0.05))
    else:
        hard = read_rows(HERE / "pair_hard.csv")
        jobs = [
            (int(r["n"]), r["family"], int(r["instance"]), 0.2)
            for r in hard
            if float(r["each_error_bound"]) > 0.1
        ]
    with ProcessPoolExecutor(
        3, initializer=pairs.configure, initargs=(2 if args.panel else 1,)
    ) as pool:
        write_rows(
            "pair_drift_panel.csv" if args.panel else "pair_drift.csv",
            list(pool.map(evaluate, jobs)),
        )
