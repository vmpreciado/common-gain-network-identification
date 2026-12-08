"""Exact finite-window simulation of the retained Hann Fourier coefficients.

The white innovations' rectangular Fourier vectors are independent across positive
bins. A periodic Hann uses three adjacent vectors. We draw the resulting independent
circular responses jointly with the terminal state, then restore the boundary term.
This avoids generating or storing 171 days of discarded time-domain coordinates.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov

from bound_study.design import sequence, power_profile
from bound_study.model import BINS, LENGTH, LOW, HIGH
from gain_resolution.pairs import state_model
from record_only.simulation import CALENDAR
from validate_reconstruction import DT


def positive_root(matrix):
    """Thin root, dropping only eigenvalues at numerical precision."""
    values, vectors = np.linalg.eigh((matrix + matrix.conj().T) / 2)
    scale = max(values[-1], np.finfo(float).tiny)
    if values[0] < -max(2e-11 * scale, 5e-14):
        raise ArithmeticError(f"Nonpositive covariance: {values[0]} of {scale}")
    keep = values > max(3e-14 * scale, 1e-21)
    return vectors[:, keep], np.sqrt(values[keep])


@dataclass
class Driver:
    maps: list
    tail: np.ndarray
    stationary: np.ndarray


@dataclass
class Mode:
    transition: np.ndarray
    boundary: np.ndarray
    drivers: list


def window_mode(graph, gain):
    n = len(graph)
    F, private, common = state_model(graph, gain)
    step = expm(DT * F)
    terminal = np.linalg.matrix_power(step, LENGTH)
    identity = np.eye(len(F))
    triplets = BINS[:, None] + np.array([-1, 0, 1])
    phase = np.exp(2j * np.pi * triplets / LENGTH)
    resolvent = np.linalg.inv(phase[..., None, None] * identity - step)
    instrument = resolvent[..., :n, :]
    taper_weights = np.sqrt(DT / (3. * LENGTH / 8)) * np.array([-.25, .5, -.25])
    # E[DFT(e) terminal_innovation^T] = R times this geometric sum.
    terminal_cross = (phase[..., None, None] * np.linalg.solve(
        identity - phase[..., None, None] * step.T,
        np.broadcast_to(identity - terminal.T, resolvent.shape)))
    boundary = np.sum((taper_weights * phase)[..., None, None] * instrument, axis=1)
    drivers = []
    # Two positive-definite endpoint laws avoid conditioning on almost singular
    # common-source-only responses. Covariance is affine in the driving power.
    for diffusion in (private + LOW*common, private + HIGH*common):
        stationary = solve_continuous_lyapunov(F, -diffusion)
        increment = stationary - step @ stationary @ step.T
        weighted = instrument @ increment
        freq_cov = LENGTH * np.sum(taper_weights[None, :, None, None]**2
                    * (weighted @ instrument.conj().swapaxes(-1,-2)), axis=1)
        cross = np.sum(taper_weights[None,:,None,None] * (weighted @ terminal_cross), axis=1)
        residual = stationary - terminal @ stationary @ terminal.T
        maps = []
        for covariance, xcov in zip(freq_cov, cross):
            vectors, roots = positive_root(covariance)
            load = (vectors * roots).T / np.sqrt(2.)
            projection = (vectors.conj().T @ xcov) / roots[:, None]
            end = np.sqrt(2.) * np.concatenate((projection.real, projection.imag))
            mapping = np.column_stack((np.vstack((load.real, -load.imag)),
                                       np.vstack((load.imag, load.real)), end))
            maps.append(np.ascontiguousarray(mapping))
            residual -= end.T @ end
        vec, roots = positive_root(residual)
        drivers.append(Driver(maps, np.ascontiguousarray((vec * roots).T), stationary))
    return Mode(terminal, boundary, drivers)


def offsets(n):
    windows, dwell = CALENDAR[n]
    cycles = windows // (9*dwell)
    return np.array([cycles//4, cycles//2, cycles]), dwell


def draw_window_noise(mode, power, rng):
    n = mode.boundary.shape[1]
    count = len(power)
    u = np.empty((count, len(BINS), n), complex)
    end = np.zeros((count, len(mode.transition)))
    for driver_index, driver in enumerate(mode.drivers):
        mass = (power - LOW)/(HIGH - LOW) if driver_index else (HIGH-power)/(HIGH-LOW)
        scale = np.sqrt(mass)[:,None]
        for f, mapping in enumerate(driver.maps):
            w = rng.standard_normal((count, len(mapping))) @ mapping
            w *= scale
            if driver_index:
                u[:, f].real += w[:, :n]
                u[:, f].imag += w[:, n:2*n]
            else:
                u[:, f].real = w[:, :n]
                u[:, f].imag = w[:, n:2*n]
            end += w[:, 2*n:]
        end += (rng.standard_normal((count, len(driver.tail))) @ driver.tail) * scale
    return u, end


def simulate(graph, gains, duration_factor, seed, chunk_cycles=16, *, drift=.06, last_prefix=2, cycle_grams=None,
             power_kind="aligned", randomize_order=False):
    n = len(graph)
    checkpoints, dwell = offsets(n)
    checkpoints *= duration_factor
    width = 9*dwell
    total = int(checkpoints[-1]*width)
    commands, physical, keep = sequence(total, dwell, 2)
    power = power_profile(power_kind, commands, keep, total, dwell, drift)
    if randomize_order:
        order_rng = np.random.default_rng([20261208, *seed])
        # Each cycle retains three complete visits per gain; redraw every triad.
        assignments = np.argsort(order_rng.random((3*checkpoints[-1], 3)), axis=1).ravel()
        commands = np.repeat(assignments,dwell)
        physical = commands.copy()
        physical[dwell::dwell] = commands[dwell-1:-1:dwell]
    modes = [window_mode(graph, gain) for gain in gains]
    rng = np.random.Generator(np.random.SFC64(seed))
    mass = (power[0]-LOW)/(HIGH-LOW)
    low, high = modes[physical[0]].drivers
    stationary = (1-mass)*low.stationary + mass*high.stationary
    state = np.linalg.cholesky(stationary) @ rng.standard_normal(len(stationary))
    gram = np.zeros((len(BINS), 3, n, n), complex)
    counts = np.zeros(3, int)
    snapshots = []
    done = 0
    for checkpoint in checkpoints[:last_prefix+1]:
        while done < checkpoint:
            cycles = min(checkpoint - done, chunk_cycles)
            sl = slice(done*width,(done+cycles)*width)
            levels, powers, retained = physical[sl], power[sl], keep[sl]
            terminal_noise = np.empty((len(levels), len(state)))
            circular = []
            for r,mode in enumerate(modes):
                ix = np.flatnonzero(levels == r)
                values, terminal_noise[ix] = draw_window_noise(mode, powers[ix], rng)
                circular.append((ix,values))
            difference = np.empty_like(terminal_noise)
            for t, level in enumerate(levels):
                new = modes[level].transition @ state + terminal_noise[t]
                difference[t] = state - new
                state = new
            for r, (ix, values) in enumerate(circular):
                take = retained[ix]
                selected = ix[take]
                correction = difference[selected] @ modes[r].boundary.reshape(-1, len(state)).T
                y = (values[take] + correction.reshape(-1, len(BINS), n)).transpose(1,2,0)
                if cycle_grams is not None:
                    # Each row belongs to one complete nine-dwell cycle.
                    ys = y.reshape(len(BINS), n, cycles, -1).transpose(2,0,1,3)
                    cycle_grams[done:done+cycles,:,r] = ys @ ys.conj().swapaxes(-1,-2)
                gram[:,r] += y @ y.conj().swapaxes(-1,-2)
                counts[r] += len(selected)
            done += cycles
        assert (counts == 3*checkpoint*(dwell-2)).all()
        snapshots.append((gram.copy()/counts[0], counts[0]))
    return snapshots
