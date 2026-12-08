"""Compute where the local lower enclosure reaches zero on the archived pilot graphs."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from bound_study.model import Z, noise
from gain_study.inference import adjoint
from record_only.simulation import topology


def run(reference):
    n = int(reference["n"])
    graph, _ = topology(n, int(reference["seed"]), reference["family"], 1, 0.4)
    center = 0.9
    m = Z[:, None, None] * np.eye(n) - center * graph
    r = np.linalg.norm(np.linalg.inv(m), ord=2, axis=(-2, -1))
    d = np.linalg.norm(
        adjoint(m) @ np.linalg.solve(noise(n, 1.0), m), ord=2, axis=(-2, -1)
    )
    sigma = float(reference["local_slope"])

    def bound(radius):
        inflated = r / (1 - center * radius * r)
        change = np.abs(Z) * center * radius * r * inflated * (inflated + r)
        return sigma - np.linalg.norm(2 * d * change) / np.sqrt(len(Z))

    assert abs(bound(0.001) - float(reference["lower_radius_0001"])) < 1e-8
    radius = brentq(bound, 0, 0.99 / (center * max(r)))
    return dict(
        n=n, family=reference["family"], seed=reference["seed"], zero_radius=radius
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    path = parser.parse_args().evidence
    with (path / "local_condition.csv").open(newline="") as f:
        rows = [run(r) for r in csv.DictReader(f)]
    with (path / "local_radius.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for n in (12, 20, 32):
        radii = [r["zero_radius"] for r in rows if r["n"] == n]
        print(n, min(radii), max(radii))
