"""Generate held-out topologies and paired output-only experiments at fixed calendar budgets."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from bound_study.design import sequence, power_profile
from bound_study.model import BINS, LENGTH, Z, WINDOW, Mode, gains, graph
from drift_study.recording import affine_noise
from gain_study.inference import adjoint, fit_spectra
from gain_study.recordings import block_law
from gain_study.study import write_csv
from validate_reconstruction import LEAK
from .inference import (
    Estimate,
    estimate,
    simultaneous,
    validate_candidate,
    candidate_from_record,
    efficient_information,
)


HERE = Path(__file__).resolve().parent
LEVELS = gains(0.20)
CALENDAR = {12: (14400, 25), 20: (10800, 30), 32: (14400, 32)}


@lru_cache(maxsize=64)
def topology(n, instance, family, count, beta):
    rng = np.random.default_rng([420673, n, instance])
    if family == "regular":
        g = graph(n, instance + 100).copy()
    elif family in ("uneven", "uneven_peripheral"):
        for _ in range(10000):
            ring = rng.permutation(n)
            g = np.zeros((n, n))
            g[ring, np.roll(ring, 1)] = 0.6
            targets, sources = np.where((g == 0) & ~np.eye(n, dtype=bool))
            a, b = rng.lognormal(0, 1.25, (2, n))
            prob = a[targets] * b[sources]
            ix = rng.choice(len(prob), size=n, replace=False, p=prob / prob.sum())
            g[targets[ix], sources[ix]] = 0.4
            ins, outs = (g != 0).sum(1), (g != 0).sum(0)
            rho = max(np.abs(np.linalg.eigvals(g)))
            if (
                0.94 <= rho <= 1.04
                and min(ins.max(), outs.max()) >= 4
                and max(ins.min(), outs.min()) == 1
            ):
                break
        else:
            raise RuntimeError("Could not draw requested degree and stability range")
    else:
        raise ValueError("Unknown graph family")
    ii, jj = np.where(g == 0.4)
    rng_order = rng.permutation(len(ii))
    ii, jj = ii[rng_order], jj[rng_order]
    degree = (g != 0).sum(axis=1)[ii] + (g != 0).sum(axis=0)[jj]
    first = int(
        np.argmin(degree) if family == "uneven_peripheral" else np.argmax(degree)
    )
    order = np.r_[first, np.delete(np.arange(len(ii)), first)]
    weak = np.column_stack((ii[order[:count]], jj[order[:count]]))
    g[weak[:, 0], weak[:, 1]] = beta
    return g, weak


@lru_cache(maxsize=1)
def bank_for(n, instance, family, count, beta):
    g, _ = topology(n, instance, family, count, beta)
    modes = []
    for level in LEVELS:
        one = block_law(g, level, LENGTH, BINS)
        two = block_law(g, level, LENGTH, BINS, common_power=2.0)
        p = one.stationary_root @ one.stationary_root.T
        p2 = two.stationary_root @ two.stationary_root.T
        modes.append(
            Mode(
                one.response,
                affine_noise(one.innovation_root, two.innovation_root),
                p,
                p2 - p,
            )
        )
    return modes


def observe(n, bank, total, dwell, profile, rng, reset_rng):
    commands, physical, keep = sequence(total, dwell, 2)
    power = power_profile(profile, commands, keep, total, dwell, 0.06)
    width = 9 * dwell
    nc = len(physical) // width
    split = nc // 2
    half = n * len(BINS)
    end = slice(2 * half, None)
    trans = [m.response[end] for m in bank]

    def initial(ix, source):
        m = bank[physical[ix]]
        return np.linalg.cholesky(
            m.stationary + (power[ix] - 1) * m.slope
        ) @ source.standard_normal(len(m.stationary))

    state = initial(0, rng)
    cycles = np.empty((nc, len(BINS), 3, n, n), complex)
    # The holdout uses new initial-state randomness, and innovations independent of the pilot.
    # Its clock and switching history use the same program as the continuous second half.
    validation = np.empty_like(cycles[split:])
    k = 3 * (dwell - 2)
    for c in range(nc):
        start = c * width
        loc = slice(start, start + width)
        settings, ps, mask = physical[loc], power[loc], keep[loc]
        white = rng.standard_normal((width, len(bank[0].response)))
        joint = np.empty_like(white)
        groups = [np.flatnonzero(settings == r) for r in range(3)]
        for m, ix in zip(bank, groups):
            joint[ix] = m.factor.draw(white[ix], ps[ix])
        starts = np.empty((width, len(state)))
        if c == split:
            independent = initial(start, reset_rng)
        reset_starts = None
        if c >= split and (c == split or np.any(independent != state)):
            reset_starts = np.empty_like(starts)
        for j, r in enumerate(settings):
            starts[j] = state
            state = trans[r] @ state + joint[j, end]
            if reset_starts is not None:
                reset_starts[j] = independent
                independent = trans[r] @ independent + joint[j, end]
        if c >= split and reset_starts is None:
            independent = state
        for r, (m, ix) in enumerate(zip(bank, groups)):
            take = ix[mask[ix]]
            if len(take) != k:
                raise ValueError("Unbalanced cycle")
            response = m.response[: 2 * half].T

            def moment(s):
                y = joint[take, : 2 * half] + s[take] @ response
                y = (
                    (y[:, :half] + 1j * y[:, half:])
                    .reshape(k, len(BINS), n)
                    .transpose(1, 2, 0)
                )
                return y @ adjoint(y) / k

            cycles[c, :, r] = moment(starts)
            if c >= split:
                validation[c - split, :, r] = (
                    cycles[c, :, r] if reset_starts is None else moment(reset_starts)
                )
    return cycles, validation, k


def pilot_fit(cycles, k):
    f = fit_spectra(
        cycles.mean(0),
        [k * len(cycles)] * 3,
        LEVELS,
        Z,
        stability_limit=LEAK,
        information_fn=efficient_information,
    )
    return Estimate(
        f.weights,
        f.standard_errors,
        None,
        np.sign(f.weights) * f.edges,
        len(cycles),
        f.converged,
    )


@dataclass(frozen=True)
class Case:
    n: int
    family: str
    count: int
    beta: float
    profile: str
    total: int
    dwell: int
    instance: int


def designs(reps, replication=False):
    instances = range(3, 6) if replication else range(3)
    for n, (total, dwell) in CALENDAR.items():
        for family, count, beta in [
            ("regular", 1, 0.4),
            ("uneven", 1, 0.4),
            ("uneven", 1, 0.2),
            ("uneven", 1, 0.1),
            ("uneven", (n + 3) // 4, 0.2),
            ("uneven", (n + 3) // 4, 0.1),
        ]:
            for instance in instances:
                yield Case(
                    n, family, count, beta, "aligned", total, dwell, instance
                ), reps
        if n == 20:
            for family, count, beta, profile, T in [
                ("uneven", 1, 0.0, "aligned", total),
                ("uneven", 1, 0.05, "aligned", total),
                ("uneven", 1, 0.30, "aligned", total),
                ("regular", 1, 0.2, "aligned", total),
                ("uneven", 1, 0.4, "external", total),
                ("uneven", 1, 0.2, "external", total),
                ("uneven", 1, 0.1, "external", total),
                ("uneven", 1, 0.2, "aligned", 14400),
            ]:
                for instance in instances:
                    yield Case(
                        n, family, count, beta, profile, T, dwell, instance
                    ), reps

    if replication:
        total, dwell = CALENDAR[20]
        for instance in range(6):
            for beta in (0.10, 0.20):
                yield Case(
                    20, "uneven_peripheral", 1, beta, "aligned", total, dwell, instance
                ), reps


def score(full, pilot, val, k, g, weak):
    truth = np.sign(g)
    off = ~np.eye(len(g), dtype=bool)
    loc = (weak[:, 0], weak[:, 1])
    candidate = candidate_from_record(pilot, k)
    repeat = candidate_from_record(val, k)
    lo, hi, simlabels, upper = simultaneous(full)
    ok, hold_upper = validate_candidate(candidate, val)
    gate = pilot.converged and ok
    excluded = (candidate == 0) & off
    actual_omitted = float(np.max(np.abs(g[excluded]), initial=0.0))
    bad_sign = np.any((candidate != 0) & (candidate != truth))
    exact = full.converged and np.array_equal(full.wald_sign, truth)
    pilot_exact = pilot.converged and np.array_equal(candidate, truth)
    agreement = pilot.converged and val.converged and np.array_equal(candidate, repeat)
    return dict(
        full_ok=int(full.converged),
        pilot_ok=int(pilot.converged),
        val_ok=int(val.converged),
        exact=int(exact),
        fp=int(np.sum((full.wald_sign != 0) & (truth == 0))),
        missed=int(np.sum((full.wald_sign != truth) & (truth != 0))),
        marked_selected=int(full.wald_sign[loc][0] > 0 and full.converged),
        marked_recall=(
            float(np.mean(full.wald_sign[loc] == truth[loc])) if full.converged else 0.0
        ),
        joint_cover=int(
            full.converged and np.all((lo[off] <= g[off]) & (g[off] <= hi[off]))
        ),
        simultaneous_upper=upper,
        band_edges=int(np.sum(simlabels != 0)),
        pilot_exact=int(pilot_exact),
        split_agree=int(agreement),
        agree_wrong=int(agreement and not pilot_exact),
        gate=int(gate),
        validation_upper=hold_upper,
        max_true_omitted=actual_omitted,
        false_statement=int(gate and (bad_sign or actual_omitted > hold_upper)),
        candidate_edges=int(np.sum(candidate != 0)),
        issued_040=int(gate and hold_upper < 0.4),
        issued_020=int(gate and hold_upper < 0.2),
        false_if_040=int(gate and hold_upper < 0.4 and not pilot_exact),
        false_if_020=int(gate and hold_upper < 0.2 and not pilot_exact),
    )


def run_job(job):
    case, reps = job
    n = case.n
    g, weak = topology(n, case.instance, case.family, case.count, case.beta)
    bank = bank_for(n, case.instance, case.family, case.count, case.beta)
    rows = []
    for r in range(reps):
        seeds = [902614, n, case.instance, r]
        cycles, val, k = observe(
            n,
            bank,
            case.total,
            case.dwell,
            case.profile,
            np.random.default_rng(seeds),
            np.random.default_rng([*seeds, 471]),
        )
        if (
            case.n,
            case.family,
            case.count,
            case.beta,
            case.profile,
            case.instance,
            r,
        ) == (12, "uneven", 1, 0.2, "aligned", 0, 0):
            np.savez_compressed(
                HERE / "example_recording.npz",
                spectra=cycles,
                independent_validation=val,
                windows_per_gain_cycle=k,
                gains=LEVELS,
                z=Z,
                leak=LEAK,
                split_cycle=len(cycles) - len(val),
            )
        full = estimate(cycles, k, LEVELS, Z, LEAK)
        pilot = pilot_fit(cycles[: len(cycles) - len(val)], k)
        validation = estimate(val, k, LEVELS, Z, LEAK)
        rows.append(
            dict(
                **vars(case),
                rep=r,
                days=case.total * WINDOW / 86400,
                cycles=len(cycles),
                k=k,
                **score(full, pilot, validation, k, g, weak),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--reps", type=int, default=12)
    parser.add_argument(
        "--replication",
        action="store_true",
        help="Three further graph seeds and matched peripheral edges",
    )
    args = parser.parse_args()
    prefix = "replication_" if args.replication else ""
    jobs = list(designs(args.reps, args.replication))
    # Front-load one of each size, then alternate sizes to avoid leaving a heavy last worker.
    jobs.sort(key=lambda item: (item[0].instance, -item[0].n, item[0].beta))
    graphs = []
    for c, _ in jobs:
        g, w = topology(c.n, c.instance, c.family, c.count, c.beta)
        d_in, d_out = (g != 0).sum(1), (g != 0).sum(0)
        graphs.append(
            dict(
                **vars(c),
                min_in=d_in.min(),
                max_in=d_in.max(),
                min_out=d_out.min(),
                max_out=d_out.max(),
                rho=max(np.abs(np.linalg.eigvals(g))),
                edges=np.sum(g != 0),
                marked_target=w[0, 0] + 1,
                marked_source=w[0, 1] + 1,
            )
        )
    write_csv(HERE / f"{prefix}graphs.csv", graphs)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        work = {pool.submit(run_job, job): job[0] for job in jobs}
        for count, future in enumerate(as_completed(work), 1):
            try:
                rows.extend(future.result())
            except BaseException:
                print("Failed case", work[future], flush=True)
                raise
            write_csv(HERE / f"{prefix}trials.csv", rows)
            print(f"{count}/{len(jobs)} designs; {len(rows)} trials", flush=True)
    rows.sort(
        key=lambda r: (
            r["n"],
            r["family"],
            r["count"],
            r["beta"],
            r["profile"],
            r["total"],
            r["instance"],
            r["rep"],
        )
    )
    write_csv(HERE / f"{prefix}trials.csv", rows)


if __name__ == "__main__":
    main()
