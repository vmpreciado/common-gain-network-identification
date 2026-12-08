"""Population control on the same 24 benchmark graphs for a fixed external power waveform.

Run from reproduction/ with python -m tcns_blind.schedule_control. Cycle relabeling
and scaled drift are separate interventions. The forcing is replayed on the clock.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from bound_study.design import sequence, power_profile
from bound_study.model import Z, LOW, HIGH, WINDOW, efficient_information
from gain_study.inference import fit_spectra
from record_only.simulation import topology
from validate_reconstruction import LEAK
from .drift_diagnostic import terms
from .recordings import window_mode, offsets


def block_expectation(
    modes, laws, dwell, cycles, rate, order, profile="aligned", seed=0
):
    periods = 3 if order != "fixed" or profile == "external" else 1
    width = 9 * dwell
    # Two further supercycles verify stationarity before extrapolating the bulk.
    total = 3 * periods * width
    command, _, keep = sequence(total, dwell, 2)
    if profile == "external":
        # A fixed clock wave, defined without consulting the command, with |p'| <= rate.
        period_hours = 3 * width * WINDOW / 3600
        amplitude = min(0.30, rate * period_hours / (2 * np.pi))
        power = 1 + amplitude * np.sin(
            2 * np.pi * (np.arange(total) + 0.5) / (3 * width) + 0.47
        )
    else:
        power = power_profile("aligned", command, keep, total, dwell, rate)
    if order == "random":
        rng = np.random.default_rng([20261208, seed])
        # Independently draw one balanced 27-dwell design and replay it.
        labels = np.stack([rng.permutation(3) for _ in range(3)]).ravel()
        shifts = rng.permutation(3)
        command = np.tile(
            np.repeat(np.concatenate([(labels + j) % 3 for j in shifts]), dwell), 3
        )
    elif order == "rotate":
        command = (command + (np.arange(total) // width) % periods) % 3
    physical = command.copy()
    physical[dwell::dwell] = command[dwell - 1 : -1 : dwell]
    mass = (power - LOW) / (HIGH - LOW)
    lo, hi = modes[physical[0]].drivers
    state = (1 - mass[0]) * lo.stationary + mass[0] * hi.stationary
    means, exposures = [], []
    k = 3 * (dwell - 2)
    for cycle in range(3 * periods):
        starts = np.zeros((3, *state.shape))
        mix = np.zeros(3)
        first = cycle * width
        for j in range(first, first + width):
            r, p = physical[j], mass[j]
            if keep[j]:
                starts[r] += state
                mix[r] += p
            low, high = laws[r][0]
            transition = modes[r].transition
            state = transition @ state @ transition.T + (1 - p) * low + p * high
        per_gain = []
        for r, (_, (low, high), h) in enumerate(laws):
            fraction = mix[r] / k
            per_gain.append(
                (1 - fraction) * low
                + fraction * high
                + h @ (starts[r] / k) @ h.conj().swapaxes(-1, -2)
            )
        means.append(np.stack(per_gain, axis=1))
        exposures.append(LOW + (HIGH - LOW) * mix / k)

    def average(values):
        values = np.stack(values)
        np.testing.assert_allclose(
            values[periods : 2 * periods], values[2 * periods :], rtol=2e-12, atol=5e-13
        )
        repeats, tail = divmod(cycles - periods, periods)
        return (
            values[:periods].sum(0)
            + repeats * values[periods : 2 * periods].sum(0)
            + values[periods : periods + tail].sum(0)
        ) / cycles

    return average(means), average(exposures)


def run(job):
    n, family, seed, span = job
    graph, _ = topology(n, seed, family, 1, 0.4)
    base, dwell = offsets(n)
    cycles = int(base[-1] * (20 // span) ** 2)
    levels = 0.90 + span / 100 * np.array([-0.5, 0, 0.5])
    modes = [window_mode(graph, a) for a in levels]
    laws = [terms(m) for m in modes]
    null = (graph == 0) & ~np.eye(n, dtype=bool)
    counts = np.full(3, cycles * 3 * (dwell - 2))
    rows = []
    scenarios = (
        ("fixed", 0.06, "fixed", "aligned"),
        ("scaled", 0.06 * span / 20, "fixed", "aligned"),
        ("cycle_relabel", 0.06, "rotate", "aligned"),
        ("constant", 0.0, "fixed", "aligned"),
        ("rate015", 0.015, "fixed", "aligned"),
        ("rate030", 0.030, "fixed", "aligned"),
        ("random", 0.06, "random", "aligned"),
        ("external", 0.06, "fixed", "external"),
        ("external_random", 0.06, "random", "external"),
    )
    for name, rate, order, profile in scenarios:
        spectra, power = block_expectation(
            modes, laws, dwell, cycles, rate, order, profile, seed
        )
        fit = fit_spectra(
            spectra,
            counts,
            levels,
            Z,
            stability_limit=LEAK,
            information_fn=efficient_information,
        )
        rows.append(
            dict(
                n=n,
                family=family,
                graph_id=seed,
                span=span,
                scenario=name,
                max_mean_power_gap=np.ptp(power),
                edge_max=np.max(abs(fit.weights[null])),
                median_040=np.median(fit.weights[graph == 0.40]),
                converged=int(fit.converged),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("schedule_control.csv"))
    args = parser.parse_args()
    jobs = product(
        (12, 20, 32), ("regular", "uneven"), range(39010, 39014), (20, 10, 5)
    )
    with ProcessPoolExecutor(args.workers) as pool:
        results = [row for block in pool.map(run, jobs) for row in block]
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    print(
        len(results),
        "population fits,",
        sum(r["converged"] for r in results),
        "converged",
    )


if __name__ == "__main__":
    main()
