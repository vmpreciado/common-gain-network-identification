"""Check the projected-edge claims against the recorded moments and candidate graphs."""

import argparse
import csv
import hashlib
import math
import subprocess
import sys
from statistics import median
import tempfile
import zipfile
from pathlib import Path

from evidence.witness.verify_witness import check
from evidence.witness.margin_check import replay as replay_capped

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
ARCHIVE_SHA = "7f0159ae62f8b4e1e0492c7d479815b81e6c6ca06954f9723a88d04a6cb9466f"


def indexed_table(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {r["tag"]: r for r in rows}
    assert len(rows) == len(index)
    return index


def verify_projection(reference):
    trials = indexed_table(EVIDENCE / "settled_trials.csv")
    assert trials.keys() == reference.keys() and len(trials) == 198
    for tag, row in trials.items():
        witness = reference[tag]
        assert float(witness["weight"]) > 0.40
        assert float(witness["strongest"]) >= float(witness["weight"])
        assert float(witness["accepted_score"]) < 1
        assert float(witness["stability_upper"]) < 1.2
        for field in ("source", "target"):
            assert int(witness["strongest_" + field]) == int(row[field])
        for field in ("r1", "r2"):
            assert float(witness[field]) == float(row[field])
        assert math.isclose(float(witness["strongest"]), float(row["feasible_missed"]))
        assert int(row["bound_covers"]) == 1
    for panel, count, finite, truth_passed in (
        ("original", 180, 61, 179),
        ("extension", 18, 3, 18),
    ):
        rows = [r for r in trials.values() if r["panel"] == panel]
        assert len(rows) == count
        assert sum(math.isfinite(float(r["upper90"])) for r in rows) == finite
        assert sum(float(r["true_score_upper"]) <= 1 for r in rows) == truth_passed
    example = trials["n20_regular_b0.40_k1_g4_r0"]
    assert float(example["actual_missed"]) == 0 and math.isinf(
        float(example["upper90"])
    )
    assert round(float(example["true_score_upper"]), 5) == 1.00494
    assert math.isclose(
        max(float(r["accepted_score"]) for r in reference.values()),
        0.9983940286953812,
        abs_tol=1e-9,
    )


def verify_endpoint_panel():
    with (EVIDENCE / "endpoint_grid.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 960
    expected = {
        2: [(114, 38, 0.10783), (110, 43, 0.10332), (114, 38, 0.10540)],
        3: [(92, 55, 0.12730), (85, 65, 0.13243), (78, 77, 0.13343)],
    }
    for settings, cells in expected.items():
        for span, (exact, false_edge, rmse) in zip((20, 10, 5), cells):
            cell = [
                r
                for r in rows
                if int(r["settings"]) == settings and int(r["span"]) == span
            ]
            assert {int(r["trial"]) for r in cell} == set(range(160))
            assert all(int(r["bins"]) == 6 and int(r["converged"]) for r in cell)
            assert all(
                settings * int(r["count"]) == 1536 * (20 // span) ** 2 for r in cell
            )
            assert sum(int(r["exact"]) for r in cell) == exact
            assert sum(int(r["false_edge"]) for r in cell) == false_edge
            assert abs(median(float(r["rmse"]) for r in cell) - rmse) < 0.0000051


def verify_model_check():
    with (EVIDENCE / "diagnostics.csv").open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["span"]) == 10]
    calibration = [r for r in rows if int(r["seed"]) in range(41000, 41040)]
    test = [
        r
        for r in rows
        if int(r["seed"]) in range(71000, 71080) and r["scenario"] == "fixed"
    ]
    assert len(calibration) == 80 and all(
        r["scenario"] == "constant" for r in calibration
    )
    assert len(test) == 160
    gap = sorted(float(r["gap"]) for r in calibration)[76]
    edge = sorted(float(r["max_null"]) for r in calibration)[76]
    passed = [r for r in test if float(r["gap"]) <= gap]
    assert len(passed) == 143 and sum(float(r["max_null"]) > edge for r in passed) == 68
    assert sum(float(r["max_null"]) > edge for r in test) == 75
    from scipy.stats import beta, chi2

    assert all(
        abs(x - y) < 0.0001
        for x, y in zip(beta.ppf([0.025, 0.975], 4, 77), (0.0138, 0.1057))
    )
    with (EVIDENCE / "diagnostics.csv").open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["seed"]) >= 71000]
    for span, expected in zip((20, 10, 5), ((10, 14), (9, 30), (10, 153))):
        cell = [r for r in rows if int(r["span"]) == span]
        crit = chi2.ppf(0.95, 3612) / (6 * int(cell[0]["k"]))
        assert (
            tuple(
                sum(float(r["gap"]) > crit for r in cell if r["scenario"] == sc)
                for sc in ("constant", "fixed")
            )
            == expected
        )


def verify_archive(path, reference):
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == ARCHIVE_SHA
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path) as archive:
        root = Path(tmp)
        for directory in ("recordings", "alternatives"):
            (root / directory).mkdir()
            for tag in reference:
                member = f"{directory}/{tag}.npz"
                (root / member).write_bytes(archive.read(member))
        rows = check(root / "recordings", root / "alternatives")
        truth_file = root / "truth-audit.csv"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tcns_blind.confidence_truth",
                "--cache",
                str(root / "recordings"),
                "--evidence",
                str(EVIDENCE),
                "--output",
                str(truth_file),
            ],
            cwd=ROOT / "reproduction",
            check=True,
        )
        fresh_truth = indexed_table(truth_file)
        archived_truth = indexed_table(EVIDENCE / "witness" / "truth-audit.csv")
        assert fresh_truth.keys() == archived_truth.keys()
        for tag, row in fresh_truth.items():
            for field in ("true_pass", "true_missed", "upper_covers", "true_score"):
                assert math.isclose(
                    float(row[field]), float(archived_truth[tag][field]), abs_tol=1e-9
                )

        checked = replay_capped(
            root / "recordings", root / "alternatives", root / "cap.csv"
        )
        recorded = indexed_table(EVIDENCE / "witness" / "capped.csv")
        for row in checked:
            original = recorded[row["tag"]]
            assert row["method"] == original["method"]
            for field in ("weight", "score", "margin_upper"):
                if original[field]:
                    assert math.isclose(
                        float(row[field]), float(original[field]), abs_tol=2e-9
                    )
                else:
                    assert row[field] == ""

    assert len(rows) == 198
    for r in rows:
        stored = reference[r["tag"]]
        for field, value in r.items():
            if field != "tag":
                assert math.isclose(float(stored[field]), float(value), abs_tol=2e-9)
    print(
        "Recomputed all 198 competitors from output moments and complete graph matrices."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="optional full confidence-witness archive"
    )
    args = parser.parse_args()
    reference = indexed_table(EVIDENCE / "witness" / "verified-all.csv")
    verify_projection(reference)
    verify_endpoint_panel()
    verify_model_check()
    if args.archive is not None:
        verify_archive(args.archive, reference)
    capped = indexed_table(EVIDENCE / "witness" / "capped.csv")
    trials = indexed_table(EVIDENCE / "settled_trials.csv")
    for panel, existing, total in (("original", 88, 142), ("extension", 8, 14)):
        c = [r for tag, r in capped.items() if trials[tag]["panel"] == panel]
        assert sum(r["method"] == "original" for r in c) == existing
        assert sum(r["method"] != "none found" for r in c) == total
    example = capped["n20_regular_b0.40_k1_g4_r0"]
    assert (
        float(example["weight"]) == 0.405 and float(example["margin_upper"]) < 1.08021
    )
    assert float(example["score"]) < 0.94634
    print(
        "Verified calibration transfer, six-bin fits, coverage audits and both stability classes."
    )
