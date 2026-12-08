"""Apply fixed constant-power and drift-trained cutoffs to the same held-out drifting graphs."""

import argparse
import csv
from pathlib import Path
import numpy as np
from record_only.simulation import topology
from .experiment import FAMILIES, SIZES, SPANS, SPLITS, STORE


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def replay(fits, evidence):
    rows = []
    primary = table(evidence / "calibration.csv")
    for n in SIZES:
        suffix = "" if n == 12 else f"_n{n}"
        stationary = table(evidence / f"stationary_calibration{suffix}.csv")
        for span in SPANS:
            fs = next(
                float(r["family_cut"]) for r in stationary if int(r["span"]) == span
            )
            fd = next(
                float(r["family_cut"])
                for r in primary
                if int(r["span"]) == span
                and int(r["n"]) == n
                and r["method"] == "13 bins"
                and int(r["budget"]) == 2
            )
            for family in FAMILIES:
                for seed in SPLITS["evaluation"]:
                    g, _ = topology(n, seed, family, 1, 0.4)
                    with np.load(fits / f"n{n}_{family}_{seed}_s{span}.npz") as f:
                        score = f["scores"][2, 0]
                        ok = bool(f["converged"][2, 0])
                    largest = float(
                        np.max(np.abs(score[(g == 0) & ~np.eye(n, dtype=bool)]))
                    )
                    weakest = float(np.min(score[g > 0]))
                    rows.append(
                        dict(
                            n=n,
                            span=span,
                            family=family,
                            seed=seed,
                            converged=int(ok),
                            max_null=largest,
                            min_true=weakest,
                            stationary_cut=fs,
                            drift_cut=fd,
                        )
                    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=Path, default=STORE)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    rows = replay(args.fits, args.evidence)
    with (args.evidence / "transfer_full_budget.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for n in SIZES:
        for span in SPANS:
            group = [r for r in rows if r["n"] == n and r["span"] == span]
            print(
                n,
                span,
                [
                    (
                        sum(r["min_true"] > r[cut] >= r["max_null"] for r in group),
                        sum(r["max_null"] > r[cut] for r in group),
                    )
                    for cut in ("drift_cut", "stationary_cut")
                ],
            )
