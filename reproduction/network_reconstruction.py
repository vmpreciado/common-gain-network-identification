"""Directed-network identification from intact and single-node grounding experiments.

Implements Algorithms 1 and 2 in Shahrampour and Preciado (IEEE TAC, 2015),
doi:10.1109/TAC.2014.2374711. All matrices use [target, source] indexing.

Given an intact output recording and an ordered list of grounded recordings,
use the same sampling interval, block size, and frequency bin for all of them.

    settings = dict(dt=0.25, block_length=256, bin_index=4)
    full = spectrum_at_bin(intact_outputs, **settings)
    grounded = [spectrum_at_bin(y, **settings) for y in grounded_outputs]
    topology = reconstruct(full, grounded, threshold=tau).adjacency

Choose tau in inverse spectral density units. The validation script shows how
to estimate tolerances from replicate recordings. For weights, also pass
node_response=h(jω) and eigenpair=(eigenvalue, right_eigenvector).
"""

from dataclasses import dataclass

import numpy as np


def spectrum_at_bin(samples, *, dt, block_length, bin_index):
    """Estimate the two-sided output spectral matrix at f = bin_index/(block_length*dt).

    Supply a real (time, node) array. Complete, nonoverlapping blocks use a
    periodic Hann window. A trailing incomplete block is discarded. Blocks
    can also be independently recorded trials concatenated in time.
    """
    samples = np.asarray(samples)
    if samples.ndim != 2 or samples.shape[1] == 0 or not np.isrealobj(samples):
        raise ValueError("samples must be a real (time, node) array")
    if not np.isfinite(dt) or dt <= 0 or not np.all(np.isfinite(samples)):
        raise ValueError("dt must be positive and the samples must be finite")
    if not isinstance(block_length, (int, np.integer)) or not 3 <= block_length <= len(samples):
        raise ValueError("at least one complete block of length three or greater is required")
    if not isinstance(bin_index, (int, np.integer)) or not 0 <= bin_index <= block_length // 2:
        raise ValueError("bin_index must be between zero and the Nyquist bin")

    count = len(samples) // block_length
    blocks = samples[:count * block_length].reshape(count, block_length, samples.shape[1])
    window = np.hanning(block_length + 1)[:-1]
    phase = -2j * np.pi * bin_index * np.arange(block_length) / block_length
    coefficients = np.einsum("bti,t->bi", blocks, window * np.exp(phase))
    # S[i,j] = E[Y_i conjugate(Y_j)]. Keep two-sided units at positive bins.
    return (coefficients.T @ coefficients.conj()) * (dt / (count * (window @ window)))


def _precision(spectrum):
    matrix = np.asarray(spectrum, dtype=complex)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError("a spectral matrix must be square and nonempty")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("a spectral matrix must be finite")
    scale = np.max(np.abs(matrix))
    if not np.allclose(matrix, matrix.conj().T, rtol=1e-10, atol=1e-12 * scale):
        raise ValueError("a spectral matrix must be Hermitian")
    values, vectors = np.linalg.eigh(matrix)
    tolerance = np.finfo(float).eps * len(matrix) * values[-1]
    if values[0] <= tolerance:
        raise ValueError("spectral matrix is singular or indefinite. Check excitation and block count")
    return (vectors / values) @ vectors.conj().T


def edge_scores(intact, grounded):
    """Return the measured precision drops. In the population these equal G[j,i]² / S_w.

    grounded[j] is the measured spectral matrix with node j held at zero.
    Its rows and columns retain the original order of the surviving nodes.
    The diagonal of the returned matrix is unused and set to zero.
    """
    full_diagonal = _precision(intact).diagonal().real
    n = len(full_diagonal)
    if n < 2 or len(grounded) != n:
        raise ValueError("provide one grounding experiment for each of at least two nodes")
    scores = np.zeros((n, n))
    for target, spectrum in enumerate(grounded):
        if np.shape(spectrum) != (n - 1, n - 1):
            raise ValueError(f"grounded[{target}] must omit precisely node {target}")
        keep = np.arange(n) != target
        scores[target, keep] = full_diagonal[keep] - _precision(spectrum).diagonal().real
    return scores


def input_noise_psd(intact, node_response, eigenpair):
    """Estimate the common input PSD using h(jω) and a known right eigenpair of G."""
    eigenvalue, vector = eigenpair
    precision = _precision(intact)
    vector = np.asarray(vector, dtype=complex)
    if vector.shape != (len(precision),) or not np.all(np.isfinite(vector)):
        raise ValueError("the eigenvector must be finite with one entry per node")
    norm = np.linalg.norm(vector)
    if norm == 0 or not np.isfinite(norm):
        raise ValueError("the eigenvector must have a finite nonzero norm")
    if not np.isfinite(eigenvalue) or not np.isfinite(node_response) or node_response == 0:
        raise ValueError("a finite eigenvalue and finite nonzero h(jω) are required")
    distance = abs(1 / node_response - eigenvalue)
    if distance == 0:
        raise ValueError("the supplied eigenpair places a network pole at this frequency")
    unit = vector / norm
    return float(distance**2 / np.vdot(unit, precision @ unit).real)


@dataclass
class Reconstruction:
    scores: np.ndarray
    adjacency: np.ndarray
    weights: np.ndarray | None
    noise_psd: float | None


def reconstruct(intact, grounded, *, threshold, node_response=None, eigenpair=None):
    """Recover directed edges, and optionally their nonnegative weights, at one frequency.

    threshold is in precision-drop units and may be a scalar or an (N, N)
    array of edge-specific tolerances. Pass both h(jω) and a known right
    eigenpair for weight recovery. Only edges between distinct nodes are tested.
    """
    scores = edge_scores(intact, grounded)
    threshold = np.asarray(threshold, dtype=float)
    if (threshold.shape not in ((), scores.shape)
            or not np.all(np.isfinite(threshold)) or np.any(threshold < 0)):
        raise ValueError("threshold must be finite, nonnegative, and scalar or shaped like G")
    adjacency = scores > threshold
    if (node_response is None) != (eigenpair is None):
        raise ValueError("weight recovery needs both the nodal transfer response and an eigenpair")
    if eigenpair is None:
        return Reconstruction(scores, adjacency, None, None)
    psd = input_noise_psd(intact, node_response, eigenpair)
    weights = np.sqrt(np.where(adjacency, scores, 0.0) * psd)
    return Reconstruction(scores, adjacency, weights, psd)
