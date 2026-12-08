"""Simulate independent intact/grounded recordings and score Algorithms 1 and 2.

Run python3 validate_reconstruction.py. Add --plot recovery.png for a figure.
NumPy and SciPy are required. Plotting also uses Matplotlib.
"""

import argparse

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.stats import t

from network_reconstruction import edge_scores, reconstruct, spectrum_at_bin


# G[target, source]. Each row has known total incoming weight 1.
TRUTH = np.array([
    [0.0, 0.60, 0.0, 0.0, 0.0, 0.40],
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.45, 0.0, 0.55, 0.0, 0.0],
    [0.50, 0.0, 0.50, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.55, 0.0, 0.0, 0.45, 0.0],
])
LEAK = 1.2                    # h(s) = 1/(s + LEAK)
NOISE_RATE = 2.0              # OU inputs with R_w(t) = variance * exp(-rate * |t|)
NOISE_VARIANCE = 1.5
DT = 0.25
BLOCK_LENGTH = 256
BIN = 4
OMEGA = 2 * np.pi * BIN / (DT * BLOCK_LENGTH)
NODE_RESPONSE = 1 / (LEAK + 1j * OMEGA)
GROUPS = 16                   # Independent groups used to estimate sampling uncertainty


def experiment_matrices(graph):
    yield graph
    for node in range(len(graph)):
        keep = np.arange(len(graph)) != node
        yield graph[np.ix_(keep, keep)]


def exact_experiment(matrices):
    """Obtain population spectra from the forward response for the algebraic check."""
    psd = 2 * NOISE_RATE * NOISE_VARIANCE / (NOISE_RATE**2 + OMEGA**2)
    spectra = []
    for graph in matrices:
        identity = np.eye(len(graph))
        transfer = np.linalg.solve(identity / NODE_RESPONSE - graph, identity)
        spectra.append(psd * (transfer @ transfer.conj().T))
    return spectra, psd


def measured_experiment(graph, rng, short_blocks, long_blocks):
    """Simulate stationary real output recordings. Each block starts independently."""
    n = len(graph)
    identity = np.eye(n)
    # dx = ((G - leak*I)x + w)dt, dw = -rate*w dt + sqrt(2*rate*variance) dB.
    drift = np.block([[graph - LEAK * identity, identity],
                      [np.zeros((n, n)), -NOISE_RATE * identity]])
    diffusion = np.zeros_like(drift)
    diffusion[n:, n:] = (2 * NOISE_RATE * NOISE_VARIANCE) * identity
    stationary = solve_continuous_lyapunov(drift, -diffusion)
    transition = expm(DT * drift)
    innovation = stationary - transition @ stationary @ transition.T
    initial_factor = np.linalg.cholesky(stationary)
    innovation_factor = np.linalg.cholesky(innovation)

    short_spectra, long_spectra = [], []
    count = long_blocks // GROUPS
    for _ in range(GROUPS):
        state = rng.standard_normal((count, 2 * n)) @ initial_factor.T
        samples = np.empty((count, BLOCK_LENGTH, n))
        samples[:, 0, :] = state[:, :n]
        for sample in range(1, BLOCK_LENGTH):
            kicks = rng.standard_normal(state.shape) @ innovation_factor.T
            state = state @ transition.T + kicks
            samples[:, sample, :] = state[:, :n]
        # Both budgets use the same trials up to the shorter cutoff.
        for data, output in ((samples[:short_blocks // GROUPS], short_spectra),
                             (samples, long_spectra)):
            output.append(spectrum_at_bin(data.reshape(-1, n), dt=DT,
                                          block_length=BLOCK_LENGTH, bin_index=BIN))
    return np.stack(short_spectra), np.stack(long_spectra)


def recover_measured(groups):
    """Choose edge tolerances from the recordings using a delete-one-group jackknife."""
    totals = [experiment.sum(axis=0) for experiment in groups]
    means = [total / GROUPS for total in totals]
    n = len(means[0])
    leave_one_out = []
    for k in range(GROUPS):
        subset = [(total - experiment[k]) / (GROUPS - 1)
                  for total, experiment in zip(totals, groups)]
        leave_one_out.append(edge_scores(subset[0], subset[1:]))
    estimates = np.stack(leave_one_out)
    deviations = estimates - estimates.mean(axis=0)
    standard_error = np.sqrt((GROUPS - 1) / GROUPS * (deviations**2).sum(axis=0))
    # A one-sided, Bonferroni-adjusted t cutoff. This is an approximate
    # finite-record threshold for Algorithm 1, selected without edge labels.
    critical_value = t.isf(0.05 / (n * (n - 1)), df=GROUPS - 1)
    return reconstruct(means[0], means[1:], threshold=critical_value * standard_error,
                       node_response=NODE_RESPONSE, eigenpair=(1.0, np.ones(n)))


def score(truth, result):
    edges = truth > 0
    tp = int(np.sum(result.adjacency & edges))
    fp = int(np.sum(result.adjacency & ~edges))
    fn = int(np.sum(~result.adjacency & edges))
    relative_error = np.linalg.norm(result.weights - truth) / np.linalg.norm(truth)
    return tp, fp, fn, relative_error


def plot_recovery(path, truth, results, budgets, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(10.6, 4.0), layout="constrained")
    matrices = [truth] + [result.weights for result in results]
    titles = ["True network"] + [f"{budget:,} blocks per experiment" for budget in budgets]
    vmax = max(matrix.max() for matrix in matrices)
    for ax, matrix, title in zip(axes, matrices, titles):
        im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=11, pad=9)
        ax.set_xlabel("Source node")
        ticks = np.arange(len(truth))
        ax.set_xticks(ticks, ticks + 1)
        ax.set_yticks(ticks, ticks + 1)
        ax.set_xticks(ticks[:-1] + 0.5, minor=True)
        ax.set_yticks(ticks[:-1] + 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.tick_params(which="both", length=0)
        for target, source in np.argwhere(matrix > 0):
            weight = matrix[target, source]
            ax.text(source, target, f"{weight:.2f}", ha="center", va="center",
                    color="white" if weight > 0.57 * vmax else "#142f4b", fontsize=9)
    axes[0].set_ylabel("Target node")
    figure.colorbar(im, ax=axes, shrink=0.73, label="Edge weight")
    figure.suptitle(f"Directed network recovery from simulated recordings  ·  seed {seed}",
                    fontsize=14)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--short-blocks", type=int, default=512)
    parser.add_argument("--long-blocks", type=int, default=16384)
    parser.add_argument("--plot", metavar="PATH", help="save the first seed's comparison")
    args = parser.parse_args()
    budgets = (args.short_blocks, args.long_blocks)
    if any(b % GROUPS or b * (GROUPS - 1) // GROUPS < len(TRUTH) for b in budgets):
        parser.error(f"block counts must be positive multiples of {GROUPS} with enough data to invert")
    if args.short_blocks > args.long_blocks or min(args.seeds) < 0:
        parser.error("short-blocks must be <= long-blocks and seeds must be nonnegative")

    matrices = list(experiment_matrices(TRUTH))
    spectra, true_psd = exact_experiment(matrices)
    exact = reconstruct(spectra[0], spectra[1:], threshold=1e-12,
                        node_response=NODE_RESPONSE, eigenpair=(1.0, np.ones(len(TRUTH))))
    np.testing.assert_array_equal(exact.adjacency, TRUTH > 0)
    np.testing.assert_allclose(exact.scores, TRUTH**2 / true_psd, atol=1e-12)
    np.testing.assert_allclose(exact.weights, TRUTH, atol=1e-12)
    np.testing.assert_allclose(exact.noise_psd, true_psd, rtol=1e-12)
    tp, fp, fn, relative = score(TRUTH, exact)
    print(f"Exact spectra: TP={tp} FP={fp} FN={fn} relative weight error={relative:.3e}")
    print(f"Frequency: {OMEGA / (2*np.pi):g} Hz. True two-sided input PSD: {true_psd:.6f}")
    print("seed  blocks/experiment  TP  FP  FN  relative weight error  input PSD", flush=True)
    all_metrics = [[] for _ in budgets]
    for index, seed in enumerate(args.seeds):
        streams = np.random.SeedSequence(seed).spawn(len(matrices))
        experiments = [measured_experiment(graph, np.random.default_rng(stream), *budgets)
                       for graph, stream in zip(matrices, streams)]
        results = [recover_measured(groups) for groups in zip(*experiments)]
        for budget, result, metrics in zip(budgets, results, all_metrics):
            tp, fp, fn, relative = score(TRUTH, result)
            metrics.append((tp, fp, fn, relative))
            print(f"{seed:4}  {budget:17,}  {tp:2}  {fp:2}  {fn:2}  "
                  f"{relative:20.2%}  {result.noise_psd:9.5f}", flush=True)
        if index == 0 and args.plot:
            plot_recovery(args.plot, TRUTH, results, budgets, seed)
    for budget, metrics in zip(budgets, all_metrics):
        perfect = sum(fp == fn == 0 for _, fp, fn, _ in metrics)
        median_error = np.median([relative for _, _, _, relative in metrics])
        print(f"{budget:,} blocks: exact topology {perfect}/{len(metrics)} seeds, "
              f"median relative weight error {median_error:.2%}")


if __name__ == "__main__":
    main()
