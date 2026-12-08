"""Output-only estimation across common coupling gains. Axes are frequency, gain, target, source."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


def adjoint(array):
    return array.conj().swapaxes(-1, -2)


def output_spectra(graph, gains, z, noise):
    eye = np.eye(len(graph))
    transfer = np.linalg.inv(z[:, None, None, None] * eye - gains[None, :, None, None] * graph)
    return transfer @ noise[:, None] @ adjoint(transfer)


def fisher_information(graph, gains, z, noise, fractions):
    """Efficient Fisher information per block, summed over bins, profiling one full Q per bin."""
    n = len(graph)
    target, source = np.where(~np.eye(n, dtype=bool))
    transfer = np.linalg.inv(z[:, None, None, None] * np.eye(n)
                             - gains[None, :, None, None] * graph)
    root = np.linalg.cholesky(noise)
    left = np.linalg.inv(root)[:, :, target].transpose(0, 2, 1)
    right = (transfer @ root[:, None])[:, :, source, :]
    # One real parameter for each permitted directed edge, including edges that may be zero.
    b = (gains[None, :, None, None, None] * left[:, None, :, :, None]
         * right[:, :, :, None, :])
    scores = b + adjoint(b)
    scores -= np.einsum("r,frpij->fpij", fractions, scores)[:, None]
    scores *= np.sqrt(fractions)[None, :, None, None, None]
    design = scores.transpose(2, 0, 1, 3, 4).reshape(len(source), -1)
    return (design @ design.conj().T).real


def limiting_information(graph, z, noise, normalized_gains, fractions, anchor=1.0):
    """Limit of per-block information divided by squared gain span (one bin)."""
    eye = np.eye(len(graph))
    target, source = np.where(~eye.astype(bool))
    h = np.linalg.inv(z * eye - anchor * graph)
    root = np.linalg.cholesky(noise)
    left = np.linalg.inv(root)[:, target].T
    right = (h @ h @ root)[source]
    b = z * left[:, :, None] * right[:, None, :]
    derivative = (b + adjoint(b)).reshape(len(source), -1)
    variance = fractions @ (normalized_gains - fractions @ normalized_gains)**2
    return variance * (derivative @ derivative.conj().T).real


@dataclass
class Fit:
    weights: np.ndarray
    edges: np.ndarray
    standard_errors: np.ndarray
    converged: bool


def fit_spectra(spectra, counts, gains, z, *, alpha=0.05, stability_limit=None,
                information_fn=fisher_information, start_graph=None):
    """Profile Gaussian likelihood. Counts are blocks per setting. The diagonal is known zero."""
    n = spectra.shape[-1]
    if (spectra.shape != (len(z), len(gains), n, n) or len(counts) != len(gains)
            or np.any(np.asarray(counts) <= 0) or not 0 < alpha < 1):
        raise ValueError("invalid spectra, gains, counts or family error level")
    eye = np.eye(n)
    off = ~eye.astype(bool)
    total = np.sum(counts)
    fractions = np.asarray(counts) / total
    variance = fractions @ (gains - fractions @ gains)**2
    if variance <= 0:
        raise ValueError("the experiment needs distinct gains")
    scaled_gains = gains[None, :, None, None]

    def evaluate(parameters):
        graph = np.zeros((n, n))
        graph[off] = parameters
        m = z[:, None, None, None] * eye - scaled_gains * graph
        ms = m @ spectra
        q = np.einsum("r,frij->fij", fractions, ms @ adjoint(m))
        loss = (np.linalg.slogdet(q)[1].sum()
                - 2 * np.sum(np.linalg.slogdet(m)[1] * fractions))
        gradient = 2 * np.einsum("r,frij->ij", fractions * gains,
                                 (np.linalg.inv(m).swapaxes(-1, -2)
                                  - np.linalg.solve(q[:, None], ms)).real)
        return loss, gradient[off], q

    zero = np.zeros(off.sum())
    initial_loss, _, initial_q = evaluate(zero)
    initial_info = information_fn(np.zeros_like(eye), gains, z, initial_q, fractions)
    transform = np.linalg.inv(np.linalg.cholesky(initial_info / variance)).T

    def objective(coordinates):
        loss, gradient, _ = evaluate(transform @ coordinates)
        return (loss - initial_loss) / variance, (transform.T @ gradient) / variance

    start = zero if start_graph is None else np.linalg.solve(transform, np.asarray(start_graph)[off])
    opt = minimize(objective, start, jac=True, method="L-BFGS-B",
                   options={"maxiter": 400, "ftol": 1e-13, "gtol": 1e-7, "maxcor": 25})
    params = transform @ opt.x
    graph = np.zeros_like(eye)
    graph[off] = params
    _, gradient, noise = evaluate(params)
    info = information_fn(graph, gains, z, noise, fractions)
    # A numerical stationarity check in units of a sampling standard error.
    covariance = np.linalg.inv(info) / total
    decrement = total * np.sqrt(max(0, gradient @ covariance @ gradient))
    ok = np.isfinite(decrement) and decrement < 0.05
    if stability_limit is not None:
        ok = ok and np.max(np.linalg.eigvals(graph).real) * np.max(gains) < stability_limit
    se = np.zeros_like(eye)
    se[off] = np.sqrt(np.diag(covariance))
    edges = off & (np.abs(graph) > norm.isf(alpha / (2 * off.sum())) * se)
    return Fit(graph, edges, se, bool(ok))


def plan_blocks(graph, gains, z, noise, *, probability=0.9, draws=60000, seed=601):
    """Oracle local-normal planning benchmark. The fitting routine never receives these quantities."""
    fractions = np.full(len(gains), 1 / len(gains))
    info = fisher_information(graph, gains, z, noise, fractions)
    covariance = np.linalg.inv(info) / len(gains)  # Per-setting block count is the free multiplier.
    sd = np.sqrt(np.diag(covariance))
    corr = covariance / np.outer(sd, sd)
    errors = np.random.default_rng(seed).standard_normal((draws, len(sd))) @ np.linalg.cholesky(corr).T
    parameters = graph[~np.eye(len(graph), dtype=bool)]
    edges = parameters != 0
    cutoff = norm.isf(0.05 / (2 * len(parameters)))
    signal = np.abs(parameters[edges]) / sd[edges]
    required = np.max(np.maximum(0, cutoff - np.sign(parameters[edges])*errors[:, edges])
                      / signal, axis=1)**2
    required[(np.abs(errors[:, ~edges]) > cutoff).any(axis=1)] = np.inf
    return int(np.ceil(np.quantile(required, probability))), info
