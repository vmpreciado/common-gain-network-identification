"""Use simulator truth only to audit per-record coverage against saved output moments."""

import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np
from record_only.simulation import topology
from validate_reconstruction import NOISE_RATE, OMEGA


def audit(cache, evidence, output):
    spec = importlib.util.spec_from_file_location(
        "witness_verifier", evidence / "witness" / "verify_witness.py"
    )
    witness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(witness)
    with (evidence / "settled_trials.csv").open(newline="") as f:
        cases = list(csv.DictReader(f))
    rows = []
    for r in cases:
        g, _ = topology(
            int(r["n"]),
            int(r["instance"]),
            r["family"],
            int(r["weak_count"]),
            float(r["beta"]),
        )
        with np.load(cache / (r["tag"] + ".npz")) as data:
            roots = np.sort(np.exp(-float(data["dt"]) * np.array([NOISE_RATE, OMEGA])))
            ratios, _ = witness.statistic(data, g, roots)
            missed = float(np.max(g[data["omitted"]], initial=0))
        assert np.isclose(max(ratios), float(r["true_score_upper"]), rtol=1e-9)
        assert missed == float(r["actual_missed"])
        rows.append(
            dict(
                tag=r["tag"],
                panel=r["panel"],
                true_score=max(ratios),
                true_missed=missed,
                true_pass=int(max(ratios) <= 1),
                upper_covers=int(missed <= float(r["upper90"])),
            )
        )
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(
        "Truth replay:",
        sum(r["true_pass"] for r in rows),
        "of",
        len(rows),
        "generating pairs pass;",
        sum(r["upper_covers"] for r in rows),
        "outer limits cover.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    audit(a.cache, a.evidence, a.output)
