"""Select a dwell length from a finite-record bound before generating trial data."""

import math
from pathlib import Path

import numpy as np

from gain_study.study import write_csv
from .model import BINS, HIGH, LOW, ROTATION, WINDOW, certificate_competitor, envelopes


HERE = Path(__file__).resolve().parent
ALPHA = 0.10
RATE = 0.06  # Fraction of nominal common-source power per hour.
GUARD = 2  # One actuator-delay window, then one at the commanded gain.
PRIMARY = 7200  # Wall-clock windows including every switch and discarded window.
SIZES = (12, 20, 32)
INSTANCES = (0, 1, 2)
# Rounded engineering envelopes. Verify each against the physical model for every tested graph.
CAPS = dict(v=1.25, blur=0.40, q=0.001, carry=0.15, tracking=0.10)


def parts(n, total, dwell, guard, rate, cap=CAPS, alpha=ALPHA):
    cycles = total // (9 * dwell)
    kept = dwell - guard
    if cycles < 1 or kept < 1:
        raise ValueError(
            "The schedule must retain at least one window per dwell and one full cycle"
        )
    k = 3 * cycles * kept
    x = 2 * n * math.log(9) + math.log(6 * len(BINS) / alpha)
    statistical = 4 * cap["v"] * (math.sqrt(2 * x / k) + x / k)
    step = rate * WINDOW / 3600
    drift = (8 / 9) * step * dwell / LOW
    warm = min(guard, 1)
    q = cap["q"]
    transient = cap["carry"] * q ** (2 * warm) * (1 - q ** (2 * kept)) / (kept * (1 - q * q))
    tracking = cap["tracking"] * step
    return dict(
        windows_per_gain=k,
        statistical=statistical,
        drift=drift,
        transient=transient,
        tracking=tracking,
        blur=cap["blur"],
        error=statistical + drift + transient + tracking + cap["blur"],
    )


def choose(n, total, guard=GUARD, rate=RATE):
    best = min(
        range(guard + 1, total // 9 + 1), key=lambda d: parts(n, total, d, guard, rate)["error"]
    )
    return best


def sequence(total, dwell, guard, blocked=False):
    if blocked:
        if total % 3:
            raise ValueError("Long-block comparison needs equal durations")
        dwell = total // 3
        commands = np.repeat(np.arange(3), dwell)
    else:
        commands = np.tile(np.repeat(ROTATION, dwell), total // (9 * dwell))
    offset = np.arange(len(commands)) % dwell
    keep = offset >= guard
    physical = commands.copy()
    # Excluded actuator-delay windows remain at the preceding level. The final guard
    # window uses the new level. The state and its colored inputs never restart.
    delay = max(guard - 1, 0)
    past = np.repeat(np.r_[commands[0], commands[::dwell][:-1]], dwell)
    physical[offset < delay] = past[offset < delay]
    return commands, physical, keep


def power_profile(name, commands, keep, total, dwell, rate):
    t = (np.arange(len(commands)) + 0.5) * WINDOW / 3600
    duration = total * WINDOW / 3600
    if name == "external":
        ramp = min(0.24, 0.2 * rate * duration) * (t / duration - 0.5)
        daily = min(0.09, 0.5 * rate * 24 / (2 * np.pi)) * np.sin(2 * np.pi * t / 24 + 0.4)
        shorter = min(0.075, 0.3 * rate * 5.5 / (2 * np.pi)) * np.sin(2 * np.pi * t / 5.5 - 0.9)
        return 1 + ramp + daily + shorter
    if name != "aligned":
        raise ValueError(f"Unknown disturbance profile {name}")
    cycle = 9 * dwell
    if len(commands) % cycle:
        raise ValueError("Aligned forcing is defined for the repeated nine-dwell design")
    roles, valid = commands[:cycle], keep[:cycle]
    contrast = ((roles == 2).astype(int) - (roles == 0).astype(int)) * valid
    cumulative = np.cumsum(contrast)
    center = np.median(cumulative)
    slope = -np.sign(cumulative - center)
    tied = cumulative == center
    if tied.any():
        slope[tied] = -slope.sum() / tied.sum()
    assert abs(slope.sum()) < 1e-9 and np.max(np.abs(slope)) <= 1 + 1e-10
    pattern = rate * WINDOW / 3600 * np.r_[0.0, np.cumsum(slope[:-1])]
    pattern -= (pattern.max() + pattern.min()) / 2
    # Clipping preserves the slope bound and the declared range of source powers.
    return 1 + np.tile(np.clip(pattern, LOW - 1, HIGH - 1), len(commands) // cycle)


def main():
    schedules = []
    for n in SIZES:
        for total in (3600, PRIMARY, 14400, 28800):
            for guard, rate in ((GUARD, RATE), (0, RATE), (6, RATE), (GUARD, 0.015), (GUARD, 0.24)):
                d = choose(n, total, guard, rate)
                schedules.append(
                    dict(
                        n=n,
                        total=total,
                        guard=guard,
                        rate=rate,
                        dwell=d,
                        minutes=d * WINDOW / 60,
                        **parts(n, total, d, guard, rate),
                    )
                )
    write_csv(HERE / "schedules.csv", schedules)
    physics, competitors = [], []
    for n in SIZES:
        for instance in INSTANCES:
            spans = (0.10, 0.20, 0.40) if instance == 0 else (0.20,)
            for span in spans:
                rows = envelopes(n, instance, span)
                for k, limit in CAPS.items():
                    if max(r[k] for r in rows) > limit:
                        raise ArithmeticError(f"Envelope {k} exceeded at {(n,instance,span)}")
                physics.extend(rows)
                gap = certificate_competitor(n, instance, span)
                competitors.append(
                    dict(
                        n=n,
                        instance=instance,
                        span=span,
                        upper_gap=gap,
                        maximum_usable_relative_error=1 - np.exp(-gap / 2),
                    )
                )
    write_csv(HERE / "physics.csv", physics)
    write_csv(HERE / "competitors.csv", competitors)
    print("Checked all engineering envelopes and saved prospective schedules.", flush=True)


if __name__ == "__main__":
    main()
