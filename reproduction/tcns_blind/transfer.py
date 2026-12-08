"""Full-budget graphwise cross-family calibration with disjoint training and test IDs."""

import argparse
import csv
from pathlib import Path
from itertools import product
import numpy as np
from . import experiment
from .analysis import load_panel
from .experiment import FAMILIES, SPANS, SIZES

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=Path, default=experiment.STORE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    experiment.STORE = args.fits
    rows = []
    for n, s in product(SIZES, SPANS):
        train = load_panel("calibration", n, s)[2, 0]
        test = load_panel("evaluation", n, s)[2, 0]
        for a, b in product(range(2), repeat=2):
            i = slice(40 * a, 40 * a + 40)
            j = slice(40 * b, 40 * b + 40)
            cutoff = float(np.sort(train.max_false[i])[38])
            null = test.max_false[j]
            exact = (test.min_true[j] > cutoff) & (null <= cutoff)
            rows.append(
                dict(
                    n=n,
                    span=s,
                    training=FAMILIES[a],
                    testing=FAMILIES[b],
                    cutoff=cutoff,
                    exact=exact.sum(),
                    any_false=(null > cutoff).sum(),
                    graphs=40,
                )
            )
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
