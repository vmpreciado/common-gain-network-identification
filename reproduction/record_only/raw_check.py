"""Directly simulate every raw 4 Hz sample for the eight-day, 20-node stress test."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bound_study.design import power_profile, sequence
from bound_study.model import BINS, LENGTH, Z
from drift_study.recording import affine_noise
from gain_study.recordings import sampled_dynamics
from gain_study.study import write_csv
from validate_reconstruction import DT, LEAK
from .inference import estimate, simultaneous, spectra_from_samples
from .simulation import CALENDAR, HERE, LEVELS, topology


def generate_samples(g, seed, *, total_windows=None, capture_switches=False):
    n = len(g)
    total, dwell = CALENDAR[n]
    if total_windows is not None:
        total = total_windows
    commands, physical, keep = sequence(total, dwell, 2)
    ps = power_profile("aligned", commands, keep, total, dwell, 0.06)
    cycle = np.arange(len(commands)) // (9 * dwell)
    rng = np.random.default_rng(seed)
    models = []
    for a in LEVELS:
        A, P1, R1 = sampled_dynamics(g, a)
        _, P2, R2 = sampled_dynamics(g, a, common_power=2.0)
        A_power = np.eye(len(A))
        obs = []
        for t in range(LENGTH):
            obs.append(A_power[:n])
            A_power = A_power @ A
        models.append(
            (A, P1, P2 - P1, affine_noise(R1, R2), A_power, np.concatenate(obs).T)
        )
    _, P, dP, _, _, _ = models[physical[0]]
    state = np.linalg.cholesky(P + (ps[0] - 1) * dP) @ rng.standard_normal(len(P))
    raw = np.empty((len(commands), LENGTH, n))
    if capture_switches:
        switches = np.flatnonzero(np.diff(physical)) + 1
        endpoints = np.empty((len(switches), 3, len(state)))
    for first in range(0, len(commands), 9 * dwell):
        sl = slice(first, first + 9 * dwell)
        r, power = physical[sl], ps[sl]
        free_end = np.empty((len(r), len(state)))
        starts = np.empty_like(free_end)
        groups = [np.flatnonzero(r == i) for i in range(3)]
        raw_cycle = raw[sl]
        if capture_switches:
            near_first = np.empty_like(starts)
            near_last = np.empty_like(starts)
        for (A, _, _, noise, _, _), ix in zip(models, groups):
            # Innovations are independent across individual raw time samples.
            w = rng.standard_normal((LENGTH, len(ix), len(state)))
            v = noise.draw(w, power[ix])
            free = np.zeros((len(ix), len(state)))
            for t in range(LENGTH):
                raw_cycle[ix, t, :] = free[:, :n]
                if capture_switches and t == 1:
                    near_first[ix] = free
                if capture_switches and t == LENGTH - 1:
                    near_last[ix] = free
                free = free @ A.T + v[t]
            free_end[ix] = free
        # Restore the chronological within-window trajectory from its actual starting state.
        for t, setting in enumerate(r):
            starts[t] = state
            state = models[setting][4] @ state + free_end[t]
        for mode, ix in zip(models, groups):
            raw_cycle[ix] += (starts[ix] @ mode[5]).reshape(len(ix), LENGTH, n)
        if capture_switches:
            for level, ix in enumerate(groups):
                A = models[level][0]
                left = np.flatnonzero(np.isin(switches - 1, first + ix))
                loc = switches[left] - 1 - first
                endpoints[left, 0] = (
                    starts[loc] @ np.linalg.matrix_power(A, LENGTH - 1).T
                    + near_last[loc]
                )
                right = np.flatnonzero(np.isin(switches, first + ix))
                loc = switches[right] - first
                endpoints[right, 1] = starts[loc]
                endpoints[right, 2] = starts[loc] @ A.T + near_first[loc]
    result = dict(
        outputs=raw.reshape(-1, n),
        gain_index=commands,
        keep=keep,
        cycle_index=cycle,
        bins=BINS,
        dt=DT,
        length=LENGTH,
        gains=LEVELS,
        z=Z,
        leak=LEAK,
    )
    if capture_switches:
        result.update(
            simulated_endpoints=endpoints,
            switch_windows=switches,
            before_level=physical[switches - 1],
            after_level=physical[switches],
            before_power=ps[switches - 1],
            after_power=ps[switches],
        )
    return result


def run_one(job):
    instance, beta, rep, export = job
    n = 20
    g, marked = topology(n, instance, "uneven", 1, beta)
    record = generate_samples(g, [310794, instance, rep])
    if export:
        np.savez(export, **record)
    s, k = spectra_from_samples(
        **{
            field: record[field]
            for field in (
                "outputs",
                "gain_index",
                "keep",
                "cycle_index",
                "bins",
                "dt",
                "length",
            )
        }
    )
    raw_times = record["outputs"].shape[0]
    del record
    f = estimate(s, k, LEVELS, Z, LEAK)
    lo, hi, labels, U = simultaneous(f)
    i, j = marked[0]
    off = ~np.eye(n, dtype=bool)
    return dict(
        instance=instance,
        rep=rep,
        beta=beta,
        days=8,
        n=n,
        sample_times=raw_times,
        cycles=len(s),
        converged=int(f.converged),
        exact=int(f.converged and np.array_equal(f.wald_sign, np.sign(g))),
        marked_detected=int(f.converged and f.wald_sign[i, j] == 1),
        marked_estimate=f.weights[i, j],
        marked_lo=lo[i, j],
        marked_hi=hi[i, j],
        upper=U,
        coverage=int(f.converged and np.all((g[off] >= lo[off]) & (g[off] <= hi[off]))),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--export-example",
        type=Path,
        help="Also write the first weight-0.20 raw trace as an NPZ (about 443 MB)",
    )
    p.add_argument(
        "--reps",
        type=int,
        default=4,
        help="Independent noise realizations per fixed topology",
    )
    args = p.parse_args()
    jobs = [
        (i, b, r, args.export_example if (i, b, r) == (0, 0.2, 0) else None)
        for i in range(6)
        for b in (0.1, 0.2, 0.4)
        for r in range(args.reps)
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_one, jobs))
    write_csv(HERE / "raw_check.csv", rows)
    for b in (0.1, 0.2, 0.4):
        v = [r for r in rows if r["beta"] == b]
        print(b, sum(r["exact"] for r in v), len(v), flush=True)


if __name__ == "__main__":
    main()
