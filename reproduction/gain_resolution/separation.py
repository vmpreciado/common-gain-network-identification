"""Verify the single-bin obstruction and evaluate the broadband confidence radius at benchmark truth."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.linalg import eigvalsh

from bound_study.design import power_profile, sequence
from bound_study.model import LENGTH, WINDOW, real_map
from gain_study.recordings import block_law, noise_spectra
from record_only.simulation import CALENDAR, topology
from validate_reconstruction import LEAK, NOISE_RATE, OMEGA
from .blind import write_rows


def one_bin():
    # Four two-node communities. Modes with eigenvalues .6 and 1 exchange places.
    # The two graph matrices have zero diagonal, are nonnegative and commute.
    rows = []
    for weights in ((0.0, 0.2, 0.05), (0.2, 0.0, 0.05)):
        graph = np.zeros((8, 8))
        for group in range(4):
            g = slice(2 * group, 2 * group + 2)
            graph[g, g] = [[0.0, 0.85], [0.85, 0.0]]
            for shift, weight in enumerate(weights, 1):
                other = group ^ shift
                graph[g, 2 * other : 2 * other + 2] = weight / 2
        rows.append(graph)
    c, z = 0.9, 1.2 + 1j * np.sqrt(0.99)
    I = np.eye(8)
    M = [z * I - c * g for g in rows]
    q = [m @ m.conj().T for m in M]
    F = [np.linalg.solve(m, g) for m, g in zip(M, rows)]
    np.testing.assert_allclose(F[0] + F[0].conj().T, F[1] + F[1].conj().T, atol=1e-13)
    assert np.isclose(np.max(abs(rows[0] - rows[1])), 0.1)
    assert all(np.max(np.linalg.eigvalsh(g)) < 1.2 for g in rows)
    # A fixed change of node units preserves every likelihood ratio. It gives a
    # physical 0 versus 0.40 edge, with a perfectly finite driving spectrum.
    scale = np.repeat([4.0, 1.0, 1.0, 1.0], 2)
    rows = [scale[:, None] * g / scale[None, :] for g in rows]
    q = [scale[:, None] * driving * scale[None, :] for driving in q]
    assert rows[0][0, 2] == 0 and np.isclose(rows[1][0, 2], 0.4)
    for g, driving in zip(rows, q):
        H = np.linalg.inv(z * I - c * g)
        np.testing.assert_allclose(
            H @ driving @ H.conj().T, np.diag(scale**2), atol=1e-13
        )
    result = []
    for delta in (0.4, 0.2, 0.1, 0.05, 0.025):
        # These graphs are stable at all tested settings except the high endpoint
        # of .4. Only include physically stable experiments.
        if (c + delta / 2) * 1.1 >= LEAK:
            continue
        total, mx = 0.0, 0.0
        for a in (c - delta / 2, c, c + delta / 2):
            spec = []
            for g, driving in zip(rows, q):
                H = np.linalg.inv(z * I - a * g)
                spec.append(H @ driving @ H.conj().T)
            ratios = eigvalsh(spec[1], spec[0])
            total += np.sum((ratios - 1) - np.log1p(ratios - 1)) / 3
            mx = max(mx, np.max(abs(ratios - 1)))
        result.append(
            dict(
                span=delta,
                absent_weight=rows[0][0, 2],
                present_weight=rows[1][0, 2],
                gap=mx,
                kl_per_vector=total,
                kl_over_span_fourth=total / delta**4,
                min_vectors_90=0.8 * np.log(9) / total,
            )
        )
    return result


def radius(k, n, v, F=127):
    x = 2 * n * np.log(9) + np.log(6 * F / 0.10)
    return 4 * v * (np.sqrt(2 * x / k) + x / k)


def window_cap(g, physical, keep, p, S):
    n = len(g)
    # A single diagonal time-block of the actual whitened Gaussian window vector
    # lower-bounds the full covariance cap v. Include physical history before retention.
    loc = np.flatnonzero(keep)[0]
    assert not np.any(physical[: loc + 1])
    fidx = 4
    laws = [block_law(g, 0.8, LENGTH, [fidx], common_power=a) for a in (1.0, 2.0)]
    Ps = [l.stationary_root @ l.stationary_root.T for l in laws]
    Js = [l.innovation_root @ l.innovation_root.T for l in laws]
    A = laws[0].response[2 * n :]
    C = laws[0].response[: 2 * n]
    P = Ps[0] + (p[0] - 1) * (Ps[1] - Ps[0])
    for count in range(loc):
        innovation = Js[0] + (p[count] - 1) * (Js[1] - Js[0])
        P = A @ P @ A.T + innovation[2 * n :, 2 * n :]
    innovation = Js[0] + (p[loc] - 1) * (Js[1] - Js[0])
    cov = C @ P @ C.T + innovation[: 2 * n, : 2 * n]
    scale = real_map(np.linalg.inv(np.linalg.cholesky(S)))
    vlow = np.linalg.eigvalsh(scale @ cov @ scale.T)[-1]
    return vlow


def evaluate(job):
    n, family, instance = job
    g, marked = topology(n, instance, family, 1, 0.4)
    i, j = marked[0]
    other = g.copy()
    other[i, j] = 0.0
    total, dwell = CALENDAR[n]
    commands, physical, keep = sequence(total, dwell, 2)
    p = power_profile("aligned", commands, keep, total, dwell, 0.06)
    mean_power = p[keep].mean()
    bins = np.arange(1, LENGTH // 2)
    z = LEAK + 2j * np.pi * bins / WINDOW
    nominal = noise_spectra(n, z.imag)
    eye = np.eye(n)
    private = (0.65 * (NOISE_RATE**2 + OMEGA**2) / (NOISE_RATE**2 + z.imag**2))[
        :, None, None
    ] * eye
    Q = private + mean_power * (nominal - private)

    def spectra(graph, a, driving):
        H = np.linalg.inv(z[:, None, None] * eye - a * graph)
        return H @ driving @ H.conj().transpose(0, 2, 1)

    middle = spectra(g, 0.9, Q)
    M = z[:, None, None] * eye - 0.9 * other
    Q0 = M @ middle @ M.conj().transpose(0, 2, 1)
    gap = 0.0
    for a in (0.8, 0.9, 1.0):
        true, alt = spectra(g, a, Q), spectra(other, a, Q0)
        if a == 0.9:
            np.testing.assert_allclose(true, alt, rtol=1e-11, atol=1e-11)
        for t, s in zip(true, alt):
            gap = max(gap, np.max(abs(eigvalsh(t, s) - 1)))
    vlow = window_cap(g, physical, keep, p, spectra(g, 0.8, Q)[3])
    # Number of observations even the sampling term alone needs to fall below
    # the discrepancy of this specific excluded-edge candidate at the exact spectra.
    nfreq = len(bins)
    x = 2 * n * np.log(9) + np.log(6 * nfreq / 0.1)
    y = (gap / vlow) / (2 * (np.sqrt(2 + gap / vlow) + np.sqrt(2)))
    min_k = int(np.ceil(x / y**2))
    k = int(keep.sum() // 3)
    min_days = 9 * dwell * WINDOW * np.ceil(min_k / (3 * (dwell - 2))) / 86400
    return dict(
        n=n,
        family=family,
        instance=instance,
        source=int(j + 1),
        target=int(i + 1),
        days=len(p) * WINDOW / 86400,
        k=k,
        span=0.2,
        bins=nfreq,
        v_lower=vlow,
        excluded_edge_gap=gap,
        statistical_radius_lower=radius(k, n, vlow),
        optimistic_days_for_this_norm=min_days,
        drift_envelope=8 / 9 * 0.06 * (dwell * WINDOW / 3600) / 0.7,
        guard_seconds=2 * WINDOW,
    )


def main():
    write_rows("single_bin.csv", one_bin())
    jobs = [
        (n, f, s) for n in (12, 20, 32) for f in ("regular", "uneven") for s in range(6)
    ]
    with ProcessPoolExecutor(2) as pool:
        write_rows("global_radius.csv", list(pool.map(evaluate, jobs)))


if __name__ == "__main__":
    main()
