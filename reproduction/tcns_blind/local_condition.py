"""Evaluate the local gain-contrast condition on the benchmark's 24 population controls."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from bound_study.model import Z, noise
from gain_study.inference import adjoint
from record_only.simulation import topology


def contrast_gram(resolvent, precision, z):
    """Gram matrix of E -> D z R E R + its adjoint, in real off-diagonal coordinates."""
    n = len(resolvent)
    u = z * precision @ resolvent
    v = resolvent
    cross = v @ u
    gram = np.einsum("ik,lj->ijkl", adjoint(u) @ u, v @ adjoint(v))
    gram += np.einsum("jk,li->ijkl", cross, cross)
    off = (~np.eye(n, dtype=bool)).ravel()
    return 2 * gram.real.reshape(n * n, n * n)[np.ix_(off, off)]


def evaluate(graph):
    n = len(graph)
    c = 0.90
    m = Z[:, None, None] * np.eye(n) - c * graph
    resolvent = np.linalg.inv(m)
    precision = adjoint(m) @ np.linalg.solve(noise(n, 1.0), m)
    gram = sum(contrast_gram(r, d, z) for r, d, z in zip(resolvent, precision, Z))
    sigma = np.sqrt(eigh(gram, eigvals_only=True, subset_by_index=[0, 0])[0])
    rnorm = np.linalg.norm(resolvent, ord=2, axis=(-2, -1))
    dnorm = np.linalg.norm(precision, ord=2, axis=(-2, -1))

    # An operator-norm ball about the nominal graph. Center precisions are held at
    # their known population values in this diagnostic. Both graphs can vary.
    def lower(radius):
        mnorm = rnorm / (1 - c * radius * rnorm)
        diff = abs(Z) * c * radius * rnorm * mnorm * (mnorm + rnorm)
        return (sigma - np.linalg.norm(2 * dnorm * diff)) / np.sqrt(len(Z))

    return sigma / np.sqrt(len(Z)), lower(0.001)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("local_condition.csv"))
    options = parser.parse_args()
    rows = []
    for size, family, seed in product(
        (12, 20, 32), ("regular", "uneven"), range(39010, 39014)
    ):
        graph, _ = topology(size, seed, family, 1, 0.4)
        slope, ball = evaluate(graph)
        rows.append(
            dict(
                n=size,
                family=family,
                seed=seed,
                local_slope=slope,
                lower_radius_0001=ball,
            )
        )
    with options.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for n in (12, 20, 32):
        group = [r for r in rows if r["n"] == n]
        for key in ("local_slope", "lower_radius_0001"):
            values = [r[key] for r in group]
            print(n, key, min(values), max(values))


if __name__ == "__main__":
    main()
