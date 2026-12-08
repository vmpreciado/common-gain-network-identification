"""Audit recorded edge calls and exhibit feasible 0.40 alternatives on original raw recordings."""

import csv
import io
import zipfile
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh

from gain_study.recordings import sampled_dynamics
from record_only.inference import spectra_from_samples
from record_only.raw_check import generate_samples
from record_only.simulation import topology
from .blind import HERE, write_rows
from .pairs import CENTER, SAMPLES, SPACING, design, output_block, state_model
from .separation import window_cap, radius
from bound_study.design import sequence, power_profile
from bound_study.model import noise
from record_only.simulation import CALENDAR


ROOT = HERE.parent


def read_rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def archive():
    results = []
    with zipfile.ZipFile(ROOT / "settled_bound/reproduction.zip") as archive_file:
        for row in read_rows(ROOT / "settled_bound/trials.csv"):
            n = int(row["n"])
            G, marked = topology(
                n,
                int(row["instance"]),
                row["family"],
                int(row["weak_count"]),
                float(row["beta"]),
            )
            with np.load(
                io.BytesIO(archive_file.read("recordings/" + row["tag"] + ".npz"))
            ) as rec:
                om, w = rec["omitted"], rec["weights"]
                material = np.isclose(G, 0.4)
                found = ~om & (w > 0)
                assert np.isclose(float(row["actual_missed"]), np.max(G[om], initial=0))
                results.append(
                    dict(
                        tag=row["tag"],
                        n=n,
                        panel=row["panel"],
                        edges040=int(material.sum()),
                        found040=int((found & material).sum()),
                        all040=int(np.all(found[material])),
                        all_material=int(np.all(found[G >= 0.4])),
                        cert040=int(float(row["upper90"]) < 0.4),
                        witness=float(row["feasible_missed"]),
                    )
                )
    write_rows("archive_scores.csv", results)


def residual(G, levels, z, observed):
    n = len(G)
    M = z[:, None, None, None] * np.eye(n) - levels[None, :, None, None] * G
    estimated = (M @ observed @ M.conj().transpose(0, 1, 3, 2)).mean(axis=1)
    H = np.linalg.inv(M)
    predicted = H @ estimated[:, None] @ H.conj().transpose(0, 1, 3, 2)
    errors = [
        np.max(abs(eigvalsh(S, C) - 1))
        for S, C in zip(observed.reshape(-1, n, n), predicted.reshape(-1, n, n))
    ]
    return max(errors), np.linalg.eigvalsh(estimated).min()


def original(n):
    tag = f"n{n}_uneven_b0.20_k1_g0_r0"
    G, _ = topology(n, 0, "uneven", 1, 0.2)
    with zipfile.ZipFile(ROOT / "settled_bound/reproduction.zip") as f:
        with np.load(io.BytesIO(f.read("recordings/" + tag + ".npz"))) as saved:
            om = saved["omitted"]
    for i, j in np.argwhere(om & (G == 0.0)):
        alt = G.copy()
        alt[i, j] = 0.4
        if max(np.linalg.eigvals(alt).real) < 1.2:
            break
    else:
        raise RuntimeError("No stable added edge")
    raw = generate_samples(G, [310794, 0, 0])
    bins = np.arange(1, raw["length"] // 2)
    cycles, k = spectra_from_samples(
        raw["outputs"],
        raw["gain_index"],
        raw["keep"],
        raw["cycle_index"],
        bins,
        raw["dt"],
        raw["length"],
    )
    z = raw["leak"] + 2j * np.pi * bins / (raw["dt"] * raw["length"])
    spec = cycles.mean(0)
    err, mineig = residual(alt, raw["gains"], z, spec)
    trueerr, _ = residual(G, raw["gains"], z, spec)
    total, dwell = CALENDAR[n]
    cmd, phys, keep = sequence(total, dwell, 2)
    power = power_profile("aligned", cmd, keep, total, dwell, 0.06)
    H = np.linalg.inv(z[3] * np.eye(n) - 0.8 * G)
    S = H @ noise(n, power[keep].mean())[0] @ H.conj().T
    lower = radius(k * len(cycles), n, window_cap(G, phys, keep, power, S))
    assert err < lower and trueerr < lower and mineig > 0
    return dict(
        n=n,
        tag=tag,
        source=int(j + 1),
        target=int(i + 1),
        gain_span=0.2,
        weight=0.4,
        generating_weight=G[i, j],
        marked_omitted=int(om[i, j]),
        alt_radius=err,
        fitted_input_min_eigenvalue=mineig,
        true_radius=trueerr,
        alt_spectral_radius=max(np.linalg.eigvals(alt).real),
        k=k * len(cycles),
        sampling_radius_lower=lower,
    )


def direct_pair_check():
    n = 20
    G, mark = topology(n, 0, "uneven", 1, 0.4)
    i, j = mark[0]
    alt = G.copy()
    alt[i, j] = 0
    # At the center, the least favorable model's full stationary output law matches.
    _, c0 = output_block(alt, CENTER, G)
    _, c1 = output_block(G, CENTER)
    np.testing.assert_allclose(c0, c1, atol=2e-12, rtol=3e-11)
    from scipy.linalg import expm, solve_continuous_lyapunov

    F, I, C = state_model(G, 0.8)
    step, P, _ = sampled_dynamics(G, 0.8, common_power=0.83, dt=SPACING)
    np.testing.assert_allclose(expm(SPACING * F), step, atol=1e-13)
    np.testing.assert_allclose(
        solve_continuous_lyapunov(F, -(I + 0.83 * C)), P, atol=1e-12
    )
    records = []
    contrast = [design(alt, G, a, False) for a in (0.8, 0.9, 1.0)]
    for h, g in enumerate((alt, G)):
        raw = generate_samples(g, [310794, 0, 0])
        x = raw["outputs"].reshape(-1, raw["length"], n)
        score = 0.0
        for k, d in enumerate(contrast):
            selected = x[
                raw["keep"] & (raw["gain_index"] == k), :: int(SPACING / raw["dt"])
            ]
            z = selected.reshape(-1, SAMPLES * n) @ d.directions
            score += np.einsum("bi,ij,bj->", z, d.weights, z) - len(z) * d.center
        records.append(
            dict(
                n=n,
                world="present" if h else "absent",
                source=int(j + 1),
                target=int(i + 1),
                score=score,
                correct=int((score > 0) == bool(h)),
            )
        )
    write_rows("raw_pair_check.csv", records)


if __name__ == "__main__":
    archive()
    write_rows("original_alternatives.csv", [original(n) for n in (12, 20, 32)])
    direct_pair_check()
