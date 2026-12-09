"""Rebuild the nine rows of Table I from saved optimization outputs."""

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
sys.path.insert(0, str(ROOT / "reproduction"))

from tcns_blind.analysis import graph_metrics, load_panel, matched, thresholds
from tcns_blind.experiment import FAMILIES, SIZES, SPANS, SPLITS
from tcns_blind.recordings import offsets
from verify_results import hundred


def frozen_rows(filename):
    path = EVIDENCE / filename
    digest = path.with_suffix(".sha256").read_text().split()[0]
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Frozen calibration digest mismatch for {filename}")
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def printed_rows():
    article = (ROOT / "experiment.tex").read_text()
    table = article.split(r"\begin{tabular}", 1)[1].split(r"\end{tabular}", 1)[0]
    rows = {}
    for line in table.splitlines():
        if line.count("&") != 7 or r"\%" not in line or "Nodes" in line:
            continue
        values = [v.strip() for v in line.strip().removesuffix(r"\\").split("&")]
        if values[0]:
            size = int(values[0])
        span = int(values[1].removesuffix(r"\%"))
        rows[size, span] = tuple(v.replace(",", "") for v in values[2:])
    return rows


def decision_counts(cell, cutoff):
    decisions = graph_metrics(cell, cutoff)
    return f"{decisions['exact'].sum()}/{decisions['fwer'].sum()}"


def main():
    primary = {
        (int(row["n"]), int(row["span"])): float(row["family_cut"])
        for row in frozen_rows("calibration.csv")
        if row["method"] == "13 bins" and row["budget"] == "2"
    }
    with (EVIDENCE / "transfer_full_budget.csv").open(newline="") as source:
        saved = {
            (int(row["n"]), int(row["span"]), row["family"], int(row["seed"])): row
            for row in csv.DictReader(source)
        }
    published = printed_rows()
    if len(published) != 9 or len(saved) != 720:
        raise ValueError("Incomplete published table or held-out graph summary")
    print("nodes span days windows/gain drift-exact/false constant-exact/false matched-exact recall(%)")
    for n in SIZES:
        suffix = "" if n == 12 else f"_n{n}"
        stationary = {
            int(row["span"]): float(row["family_cut"])
            for row in frozen_rows(f"stationary_calibration{suffix}.csv")
        }
        cycles, dwell = offsets(n)
        for span in SPANS:
            calibration = load_panel("calibration", n, span)[2, 0]
            cell = load_panel("evaluation", n, span)[2, 0]
            drift_cut, _, _ = thresholds(calibration, n)
            if drift_cut != primary[n, span]:
                raise ValueError(f"Drift calibration mismatch at n={n}, span={span}")
            individual = [
                saved[n, span, family, seed]
                for family in FAMILIES for seed in SPLITS["evaluation"]
            ]
            np.testing.assert_array_equal(cell.max_false, [float(r["max_null"]) for r in individual])
            np.testing.assert_array_equal(cell.min_true, [float(r["min_true"]) for r in individual])
            weights = np.ones((1, len(individual)), dtype=int)
            matched_exact, graph_risk = matched(cell, weights, familywise=True)
            matched_recall, edge_risk = matched(cell, weights, familywise=False)
            np.testing.assert_allclose([graph_risk[0], edge_risk[0]], [0.05, 0.001])
            full_cycles = int(cycles[-1]) * (20 // span) ** 2
            days = full_cycles * 9 * dwell * 64 / 86400
            windows = full_cycles * 3 * (dwell - 2)
            row = (
                f"{days:.2f}", str(windows), decision_counts(cell, drift_cut),
                decision_counts(cell, stationary[span]),
                str(round(len(individual) * matched_exact[0])),
                f"{hundred(str(matched_recall[0])):.2f}" + r"\%",
            )
            if row != published[n, span]:
                raise ValueError(f"Table I mismatch at n={n}, span={span}: {row} vs {published[n, span]}")
            print(n, span, *row[:-1], row[-1].removesuffix(r"\%"))
    print("All nine rows match. Replayed 720 calibration and 720 evaluation fits.")


if __name__ == "__main__":
    main()
