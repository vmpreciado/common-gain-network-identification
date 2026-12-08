"""Finite recordings of a stationary continuous-time stochastic network, sampled every 0.25 s."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov

from validate_reconstruction import DT, LEAK, NOISE_RATE, OMEGA


def common_filter(n):
    # A direct and a low-pass path realize the pilot's relative phases at the reference bin.
    phase = np.exp(-1j * OMEGA * 0.7 * np.arange(n))
    slow = -2 * phase.imag
    return phase.real - slow / 2, slow


def noise_spectra(n, omega):
    direct, slow = common_filter(n)
    response = direct + slow / (1 + 1j * omega[:, None] / OMEGA)
    scalar = (NOISE_RATE**2 + OMEGA**2) / (NOISE_RATE**2 + omega**2)
    return scalar[:, None, None] * (0.65 * np.eye(n)
                                    + 0.35 * response[:, :, None] * response[:, None, :].conj())


def sampled_dynamics(graph, gain, common_power=1.0, *, dt=DT):
    n = len(graph)
    d = 2*n + 2
    drift = np.zeros((d, d))
    drift[:n, :n] = gain * graph - LEAK * np.eye(n)
    drift[:n, n:2*n] = np.sqrt(0.65) * np.eye(n)
    direct, slow = common_filter(n)
    drift[:n, -2] = np.sqrt(0.35) * direct
    drift[:n, -1] = np.sqrt(0.35) * slow
    drift[n:-1, n:-1] = -NOISE_RATE * np.eye(n + 1)
    drift[-1, -2:] = [OMEGA, -OMEGA]
    diffusion = np.zeros_like(drift)
    diffusion[n:-1, n:-1] = (NOISE_RATE**2 + OMEGA**2) * np.eye(n + 1)
    diffusion[-2, -2] *= common_power
    stationary = solve_continuous_lyapunov(drift, -diffusion)
    transition = expm(dt * drift)
    innovation = stationary - transition @ stationary @ transition.T
    return transition, stationary, np.linalg.cholesky((innovation + innovation.T) / 2)


def window_kernel(length, bins):
    t = np.arange(length)
    window = np.hanning(length + 1)[:-1]
    return np.sqrt(DT / (window @ window)) * window * np.exp(-2j*np.pi*np.outer(bins, t)/length)


@dataclass
class BlockLaw:
    response: np.ndarray
    innovation_root: np.ndarray
    stationary_root: np.ndarray
    n: int
    frequencies: int


def block_law(graph, gain, length, bins, *, common_power=1.0):
    """Joint conditional Gaussian law of a block's real/imaginary DFTs and its terminal state."""
    transition, stationary, noise_root = sampled_dynamics(graph, gain, common_power)
    n, d = len(graph), len(transition)
    kernel = window_kernel(length, bins)
    taps = np.concatenate((kernel.real, kernel.imag))
    observed = np.eye(d)[:n]
    q = 2 * len(bins) * n
    response = np.vstack((np.zeros((q, d)), np.eye(d)))
    factors = np.empty((q + d, length, d))
    for t in reversed(range(length)):
        factors[:, t] = response @ noise_root
        response = response @ transition
        response[:q] += (taps[:, t, None, None] * observed).reshape(q, d)
    factors = factors.reshape(q+d, -1)
    innovation = factors @ factors.T
    return BlockLaw(response, np.linalg.cholesky(innovation), np.linalg.cholesky(stationary),
                    n, len(bins))


def block_starts(initial, innovations, transition):
    """Evaluate the consecutive AR(1) block states by doubling the lag."""
    starts = np.empty_like(innovations)
    starts[0] = initial
    starts[1:] = innovations[:-1]
    lag = 1
    power = transition
    while lag < len(starts) and np.any(power):
        starts[lag:] += starts[:-lag] @ power.T
        power = power @ power
        lag *= 2
    return starts


def measured_spectra(law, blocks, rng):
    """Exact simulation of the spectra a consecutive raw trace would yield, without storing the trace."""
    q = 2 * law.n * law.frequencies
    spectra = np.zeros((law.frequencies, law.n, law.n), dtype=complex)
    state = law.stationary_root @ rng.standard_normal(len(law.stationary_root))
    for first in range(0, blocks, 2048):
        size = min(2048, blocks - first)
        joint = rng.standard_normal((size, len(law.response))) @ law.innovation_root.T
        starts = block_starts(state, joint[:, q:], law.response[q:])
        state = law.response[q:] @ starts[-1] + joint[-1, q:]
        values = (joint[:, :q] + starts @ law.response[:q].T).reshape(
            size, 2, law.frequencies, law.n)
        coefficients = (values[:, 0] + 1j * values[:, 1]).transpose(1, 2, 0)
        spectra += coefficients @ coefficients.conj().swapaxes(-1, -2)
    return spectra / blocks


def mean_block_spectra(law):
    """Population mean of the tapered finite-window periodogram including aliasing and leakage."""
    q = 2 * law.n * law.frequencies
    initial = law.response[:q] @ law.stationary_root
    innovation = law.innovation_root[:q]
    covariance = initial @ initial.T + innovation @ innovation.T
    half = q // 2
    complex_cov = (covariance[:half, :half] + covariance[half:, half:]
                   + 1j*(covariance[half:, :half] - covariance[:half, half:]))
    return np.stack([complex_cov[i:i+law.n, i:i+law.n] for i in range(0, half, law.n)])


def raw_spectra(graph, gain, length, bins, blocks, rng):
    """Generate every real nodal time sample, then apply the FFT to consecutive Hann windows."""
    transition, stationary, noise_root = sampled_dynamics(graph, gain)
    n, d = len(graph), len(transition)
    power = np.eye(d)
    responses = []
    for _ in range(length):
        responses.append(power[:n])
        power = power @ transition
    responses = np.stack(responses).reshape(length*n, d)
    win = np.hanning(length + 1)[:-1]
    state = np.linalg.cholesky(stationary) @ rng.standard_normal(d)
    spectra = np.zeros((len(bins), n, n), dtype=complex)
    for first in range(0, blocks, 96):
        size = min(96, blocks - first)
        increments = rng.standard_normal((length, size, d)) @ noise_root.T
        free = np.zeros((size, d))
        samples = np.empty((size, length, n))
        for t in range(length):
            samples[:, t] = free[:, :n]
            free = free @ transition.T + increments[t]
        starts = block_starts(state, free, power)
        state = power @ starts[-1] + free[-1]
        samples += (starts @ responses.T).reshape(size, length, n)
        freq = np.fft.rfft(samples * win[None, :, None], axis=1)
        coeff = freq[:, bins, :].transpose(1, 2, 0)
        spectra += coeff @ coeff.conj().swapaxes(-1, -2)
    return spectra * DT / ((win @ win) * blocks)
