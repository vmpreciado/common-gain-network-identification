"""Larger directed networks, exact Gaussian window laws, and their uniform envelopes."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.sparse.csgraph import connected_components

from drift_study.recording import affine_noise
from gain_study.inference import adjoint
from gain_study.recordings import block_law, noise_spectra
from validate_reconstruction import DT, LEAK, NOISE_RATE, OMEGA


LENGTH = 256
WINDOW = LENGTH * DT
BINS = np.arange(4, 53, 4)
Z = LEAK + 2j * np.pi * BINS / WINDOW
LOW, HIGH = 0.7, 1.3
ROTATION = np.array([0, 1, 2, 1, 2, 0, 2, 0, 1])


def graph(n, instance):
    """Two edge-disjoint permutations give distinct incoming and outgoing neighbors."""
    rng = np.random.default_rng([556021, n, instance])
    order = np.arange(n)
    while True:
        p = rng.permutation(n)
        if np.any(p == order):
            continue
        while True:
            q = rng.permutation(n)
            if np.all(q != order) and np.all(q != p):
                break
        g = np.zeros((n, n))
        g[order, p] = 0.60
        g[order, q] = 0.40
        if connected_components(g, directed=True, connection="strong", return_labels=False) == 1:
            return g


def gains(span):
    return 1 + span * np.array([-1.0, -0.5, 0.0])


def noise(n, power):
    base = noise_spectra(n, Z.imag)
    private = (0.65 * (NOISE_RATE**2 + OMEGA**2) / (NOISE_RATE**2 + Z.imag**2))[
        :, None, None
    ] * np.eye(n)
    return private + power * (base - private)


def efficient_information(g, levels, z, q, fractions):
    """Exact profiled Fisher matrix using four-index products of n-by-n matrices."""
    n = len(g)
    h = np.linalg.inv(z[:, None, None, None] * np.eye(n) - levels[None, :, None, None] * g)
    a = levels[None, :, None, None] * h
    a -= np.einsum("r,frij->fij", fractions, a)[:, None]
    gram = a @ q[:, None] @ adjoint(a)
    p = np.linalg.inv(q)
    info = np.einsum("fik,flj->ijkl", p, np.einsum("r,frlj->flj", fractions, gram), optimize=True)
    for r, fraction in enumerate(fractions):
        info += fraction * np.einsum("fjk,fli->ijkl", a[:, r], a[:, r], optimize=True)
    off = (~np.eye(n, dtype=bool)).ravel()
    return 2 * info.real.reshape(n * n, n * n)[np.ix_(off, off)]


@dataclass
class Mode:
    response: np.ndarray
    factor: object
    stationary: np.ndarray
    slope: np.ndarray


@lru_cache(maxsize=4)
def mode(n, instance, level):
    g = graph(n, instance)
    law = block_law(g, level, LENGTH, BINS)
    two = block_law(g, level, LENGTH, BINS, common_power=2.0)
    p = law.stationary_root @ law.stationary_root.T
    p2 = two.stationary_root @ two.stationary_root.T
    return Mode(law.response, affine_noise(law.innovation_root, two.innovation_root), p, p2 - p)


def real_map(w):
    return np.block([[w.real, -w.imag], [w.imag, w.real]])


def complex_cov(c):
    n = len(c) // 2
    return c[:n, :n] + c[n:, n:] + 1j * (c[n:, :n] - c[:n, n:])


def largest(matrix):
    return np.linalg.eigvalsh((matrix + matrix.conj().T) / 2)[-1]


def op(matrix):
    return np.linalg.norm(matrix, ord=2)


def envelopes(n, instance, span):
    """Verify finite-window bias, mixing, and Gaussian covariance caps before drawing data."""
    g = graph(n, instance)
    grid = gains(span)
    bank = [mode(n, instance, a) for a in grid]
    half = n * len(BINS)
    end = slice(2 * half, None)
    q = max(op(m.response[end]) for m in bank)
    if q >= 1:
        raise ValueError("A different state norm or a longer window is needed for this envelope")
    pmax = max(
        max(largest(m.stationary + (HIGH - 1) * m.slope) for m in bank),
        max(
            largest(m.factor.baseline[end, end] + (HIGH - 1) * m.factor.common[end, end])
            for m in bank
        )
        / (1 - q * q),
    )
    dp = max(op(m.slope) for m in bank)
    spectra = [noise(n, power) for power in (LOW, HIGH)]
    rows = []
    for f, z in enumerate(Z):
        v, blur, c2 = 0.0, 0.0, 0.0
        ix = np.r_[np.arange(f * n, (f + 1) * n), np.arange(half + f * n, half + (f + 1) * n)]
        for level, m in zip(grid, bank):
            h = np.linalg.inv(z * np.eye(n) - level * g)
            min_s = h @ spectra[0][f] @ h.conj().T
            w = np.linalg.inv(np.linalg.cholesky(min_s))
            wr = real_map(w)
            c = wr @ m.response[ix]
            cr = op(c)
            c2 = max(c2, op(c[:n] + 1j * c[n:]) ** 2)
            diag, cross = 0.0, 0.0
            for p, Q in zip((LOW, HIGH), spectra):
                cov = m.factor.baseline[np.ix_(ix, ix)] + (p - 1) * m.factor.common[np.ix_(ix, ix)]
                frozen = m.stationary + (p - 1) * m.slope
                target = w @ h @ Q[f] @ h.conj().T @ w.conj().T
                blur = max(blur, op(complex_cov(c @ frozen @ c.T + wr @ cov @ wr.T) - target))
                diag = max(diag, largest(wr @ cov @ wr.T) + pmax * cr**2)
                cross = max(
                    cross,
                    op(
                        (m.factor.baseline[end][:, ix] + (p - 1) * m.factor.common[end][:, ix])
                        @ wr.T
                    ),
                )
            v = max(v, diag + 2 * cr * (q * pmax * cr + cross) / (1 - q))
        rows.append(
            dict(
                n=n,
                instance=instance,
                span=span,
                bin=int(BINS[f]),
                v=v,
                blur=blur,
                q=q,
                carry=c2 * pmax,
                tracking=c2 * dp / (1 - q * q),
            )
        )
    return rows


def certificate_competitor(n, instance, span):
    """An upper bound on wrong-topology separation, matching the middle gain exactly."""
    g = graph(n, instance)
    grid = gains(span)
    Q = noise(n, 1.0)
    h = np.linalg.inv(Z[:, None, None, None] * np.eye(n) - grid[None, :, None, None] * g)
    s = h @ Q[:, None] @ adjoint(h)
    roots = np.linalg.cholesky(s)
    w = np.linalg.inv(roots)
    # Any one deleted edge upper-bounds the infimum. Check several without using recorded data.
    values = []
    for i, j in np.argwhere(g == 0.4)[:6]:
        other = g.copy()
        other[i, j] = 0.0
        m = Z[:, None, None, None] * np.eye(n) - grid[None, :, None, None] * other
        q = m[:, 1] @ s[:, 1] @ adjoint(m[:, 1])
        h2 = np.linalg.inv(m)
        relative = w @ h2 @ q[:, None] @ adjoint(h2) @ adjoint(w)
        eig = np.linalg.eigvalsh(relative)
        values.append(np.max(np.abs(np.log(eig))))
    return min(values)
