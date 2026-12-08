"""Continuous-state recordings with changes in coupling and common-source power."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from gain_study.recordings import block_law, sampled_dynamics
from gain_study.study import LENGTH, setup
from validate_reconstruction import DT, TRUTH


GAINS, BINS, Z, NOISE = setup(0.20, "band")
PER_GAIN = 2385
DWELL = 53
WINDOW = DT * LENGTH
MIDTIME = (np.arange(3 * PER_GAIN) + 0.5) * WINDOW
ROTATION = [0, 1, 2, 1, 2, 0, 2, 0, 1]
NODES = len(TRUTH)
FREQUENCIES = len(BINS)
FOURIER_COORDS = 2 * NODES * FREQUENCIES                    # Real and imaginary output coefficients per window.


@lru_cache(maxsize=None)
def schedule(name):
    if name == "blocked":
        return np.repeat(np.arange(3), PER_GAIN)
    if name == "interleaved":
        return np.tile(np.repeat(ROTATION, DWELL), PER_GAIN // (3 * DWELL))
    raise ValueError(f"Unknown gain schedule {name}")


def powers(settings, kind, change, phase=0.0):
    time = (np.arange(len(settings)) + 0.5) * WINDOW
    duration = len(settings) * WINDOW
    if kind == "ramp":
        shape = time / duration - 0.5
    elif kind == "locked":
        shape = (settings - 1) / 2
    elif kind == "low_dip":
        # Centered vertex of the three-mean range constraint, selected by the local calculation.
        shape = np.where(settings == 0, -2/3, 1/3)
    elif kind == "ramp_daily":
        # change is the end-to-end linear component. The daily sine separately has
        # the same peak-to-peak size and a trial-specific phase.
        shape = time / duration - 0.5 + 0.5*np.sin(2*np.pi*time/86400 + phase)
    else:
        raise ValueError(f"Unknown power profile {kind}")
    power = 1.0 + change * shape
    if np.min(power) <= 0:
        raise ValueError("Driving power must be positive")
    return power


def covariance(root):
    return root @ root.T


@dataclass
class AffineNoise:
    """A square root for each covariance C(1) + (power - 1) C_common."""
    basis: np.ndarray
    fractions: np.ndarray
    baseline: np.ndarray
    common: np.ndarray

    def draw(self, white, power):
        scale = np.sqrt(1 + (power - 1)[:, None] * self.fractions)
        return (white * scale) @ self.basis.T


def affine_noise(root_one, root_two):
    baseline = covariance(root_one)
    common = covariance(root_two) - baseline
    white = np.linalg.solve(root_one, common)
    white = np.linalg.solve(root_one, white.T).T
    fractions, vec = np.linalg.eigh((white + white.T) / 2)
    if fractions[0] < -2e-5 or fractions[-1] > 1 + 2e-5:
        raise ArithmeticError("Source decomposition lost positive semidefiniteness")
    return AffineNoise(root_one @ vec, np.clip(fractions, 0, 1), baseline, common)


@dataclass
class Dynamics:
    response: np.ndarray
    innovation: AffineNoise
    stationary: np.ndarray
    stationary_common: np.ndarray
    sample_transition: np.ndarray
    sample_innovation: AffineNoise


@lru_cache(maxsize=None)
def dynamics(r):
    gain = GAINS[r]
    first = block_law(TRUTH, gain, LENGTH, BINS)
    second = block_law(TRUTH, gain, LENGTH, BINS, common_power=2)
    transition, stationary, root_one = sampled_dynamics(TRUTH, gain)
    _, stationary_two, root_two = sampled_dynamics(TRUTH, gain, common_power=2)
    return Dynamics(first.response, affine_noise(first.innovation_root, second.innovation_root),
                    stationary, stationary_two - stationary, transition, affine_noise(root_one, root_two))


def raw_innovations(model, local_power, rng):
    """Generate each real output sample conditional on a zero initial window state."""
    count = len(local_power)
    dim = len(model.stationary)
    joint = np.empty((count, FOURIER_COORDS + dim))
    taper = np.hanning(LENGTH + 1)[:-1]
    normalization = np.sqrt(DT / (taper @ taper))
    for first in range(0, count, 128):
        p = local_power[first:first+128]
        white = rng.standard_normal((LENGTH, len(p), dim))
        increments = model.sample_innovation.draw(white, p)
        free = np.zeros((len(p), dim))
        samples = np.empty((len(p), LENGTH, NODES))
        for t in range(LENGTH):
            samples[:, t] = free[:, :NODES]
            free = free @ model.sample_transition.T + increments[t]
        fft = normalization * np.fft.rfft(samples * taper[None, :, None], axis=1)[:, BINS]
        joint[first:first+len(p)] = np.column_stack((fft.real.reshape(len(p), -1),
                                                    fft.imag.reshape(len(p), -1), free))
    return joint


def measured(settings, power, rng, raw=False):
    """Draw a single chronological record, carrying the full state across every gain switch."""
    bank = [dynamics(r) for r in range(3)]
    dim = len(bank[0].stationary)
    first = bank[settings[0]]
    initial = first.stationary + (power[0]-1)*first.stationary_common
    state = np.linalg.cholesky(initial) @ rng.standard_normal(dim)
    joint = np.empty((len(settings), FOURIER_COORDS+dim))
    white = None if raw else rng.standard_normal(joint.shape)
    groups = [np.flatnonzero(settings == r) for r in range(3)]
    for model, ix in zip(bank, groups):
        if raw:
            joint[ix] = raw_innovations(model, power[ix], rng)
        else:
            joint[ix] = model.innovation.draw(white[ix], power[ix])
    transitions = [b.response[FOURIER_COORDS:] for b in bank]
    starts = np.empty((len(settings), dim))
    for j, r in enumerate(settings):
        starts[j] = state
        state = transitions[r] @ state + joint[j, FOURIER_COORDS:]
    spectra = []
    for model, ix in zip(bank, groups):
        values = (joint[ix, :FOURIER_COORDS] + starts[ix] @ model.response[:FOURIER_COORDS].T).reshape(-1, 2, FREQUENCIES, NODES)
        coeff = (values[:, 0] + 1j*values[:, 1]).transpose(1, 2, 0)
        spectra.append((coeff @ coeff.conj().swapaxes(-1, -2)) / len(ix))
    return np.stack(spectra, axis=1)


def expected(settings, power):
    """Exact mean tapered spectra, including carryover and window bias, without random draws."""
    bank = [dynamics(r) for r in range(3)]
    first = bank[settings[0]]
    state_cov = first.stationary + (power[0]-1)*first.stationary_common
    state_sums = np.zeros((3, *state_cov.shape))
    for r, p in zip(settings, power):
        state_sums[r] += state_cov
        model = bank[r]
        a = model.response[FOURIER_COORDS:]
        state_cov = (a @ state_cov @ a.T + model.innovation.baseline[FOURIER_COORDS:, FOURIER_COORDS:]
                     + (p-1) * model.innovation.common[FOURIER_COORDS:, FOURIER_COORDS:])
    spectra = []
    for r, model in enumerate(bank):
        ix = settings == r
        response = model.response[:FOURIER_COORDS]
        cov = (response @ (state_sums[r] / ix.sum()) @ response.T
               + model.innovation.baseline[:FOURIER_COORDS, :FOURIER_COORDS]
               + (np.mean(power[ix])-1) * model.innovation.common[:FOURIER_COORDS, :FOURIER_COORDS])
        h = FOURIER_COORDS // 2
        c = cov[:h, :h] + cov[h:, h:] + 1j*(cov[h:, :h] - cov[:h, h:])
        spectra.append(np.stack([c[k:k+NODES, k:k+NODES] for k in range(0, h, NODES)]))
    return np.stack(spectra, axis=1)
