"""Check the manuscript's reported outcomes against the included numerical evidence."""

import csv
from decimal import Decimal, ROUND_HALF_UP
import hashlib
from math import isclose
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"


def rows(name):
    with (EVIDENCE / (name + ".csv")).open(newline="") as file:
        return list(csv.DictReader(file))


def grouped(records, **fields):
    return [r for r in records if all(r[k] == str(v) for k, v in fields.items())]


def hundred(x):
    return (100 * Decimal(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def main():
    calibration = EVIDENCE / "calibration.csv"
    assert (
        hashlib.sha256(calibration.read_bytes()).hexdigest()
        == calibration.with_suffix(".sha256").read_text().split()[0]
    )
    full, each = rows("primary_full_budget"), rows("heldout_full_budget")
    assert len(full) == 9 and len(each) == 2160
    paper = (ROOT / "experiment.tex").read_text()
    # Read the typeset table itself. The size is printed only in the first row of each group.
    tab = paper.split(r"\begin{tabular}", 1)[1].split(r"\end{tabular}", 1)[0]
    printed = []
    transfers = rows("transfer_full_budget")
    for line in tab.splitlines():
        if r"\%" not in line or line.count("&") != 7 or "Nodes" in line:
            continue
        n, span, days, count, drift_pair, stationary_pair, exact, recall = [
            k.strip() for k in line.strip().removesuffix(r"\\").split("&")
        ]
        size = int(n) if n else size
        frozen, false_graphs = map(int, drift_pair.split("/"))
        transfer = grouped(transfers, n=size, span=int(span.removesuffix(r"\%")))
        assert len(transfer) == 80
        for column, observed in (
            ("drift_cut", drift_pair),
            ("stationary_cut", stationary_pair),
        ):
            keep = [
                float(r["min_true"]) > float(r[column]) >= float(r["max_null"])
                for r in transfer
            ]
            any_false = [float(r["max_null"]) > float(r[column]) for r in transfer]
            assert observed == f"{sum(keep)}/{sum(any_false)}"
        printed.append(
            (
                size,
                int(span.removesuffix(r"\%")),
                float(days),
                int(count.replace(",", "")),
                int(frozen),
                int(false_graphs),
                int(exact),
                Decimal(recall.removesuffix(r"\%")),
            )
        )
    assert len(printed) == 9
    op = rows("operating_points")
    for n, span, days, count, frozen, false_graphs, exact, recall in printed:
        (cell,) = grouped(full, n=n, span=span)
        scores = grouped(each, n=n, span=span, method="13 bins")
        assert (
            len(scores) == 80
            and len({(r["family"], r["graph_id"]) for r in scores}) == 80
        )
        assert sum(int(r["converged"]) for r in scores) == 80
        assert sum(float(r["FW_exact"]) for r in scores) == frozen
        assert frozen == round(80 * float(cell["FW_exact"])) and exact == round(
            80 * float(cell["roc_graph"])
        )
        assert false_graphs == round(80 * float(cell["FW_fwer"]))
        assert recall == hundred(cell["roc_edge"])
        assert abs(days - float(cell["calendar_days"])) < 0.005 and count == int(
            cell["per_gain_windows"]
        )
        (row,) = grouped(op, n=n, span=span, method="13 bins", budget=2)
        assert isclose(float(row["roc_graph_risk"]), 0.05) and isclose(
            float(row["roc_edge_risk"]), 0.001
        )
    stationary = rows("stationary_control")
    assert len(stationary) == 3 and all(
        float(r["roc_graph"]) == 0.95 and float(r["roc_edge"]) == 1 for r in stationary
    )
    for size, expected in [
        (12, (87.5, 71.25, 92.5)),
        (20, (56.25, 36.84, 68.75)),
        (32, (28.75, 16.25, 43.75)),
    ]:
        (row,) = grouped(
            rows("paired_differences"),
            n=size,
            from_span=10,
            to_span=5,
            metric="roc_graph",
            uncertainty="matched held-out risk",
        )
        for k, v in zip(("difference", "upper95", "lower95"), expected):
            assert abs(-100 * float(row[k]) - v) < 0.006
    drift = rows("population_drift_diagnostic")
    for rate, span, value, tol in [
        (0.06, 20, 0.054, 0.0005),
        (0.06, 5, 0.178, 0.0005),
        (0.0, 20, 0.0082, 0.00005),
        (0.0, 5, 0.0078, 0.00005),
    ]:
        sample = grouped(drift, n=12, rate=rate, span=span)
        assert (
            len(sample) == 8
            and abs(median(float(r["max_abs_null"]) for r in sample) - value) < tol
        )
    archive = rows("settled_trials")
    for panel, n, limit in (("original", 180, 0.405), ("extension", 18, 0.45)):
        group = grouped(archive, panel=panel)
        assert len(group) == n and all(not int(r["certifies_below_040"]) for r in group)
        assert isclose(min(float(r["feasible_missed"]) for r in group), limit)
    old = grouped(rows("archive_scores"), panel="original")
    assert (
        sum(int(r["edges040"]) for r in old) == 3576
        and sum(int(r["found040"]) for r in old) == 3572
    )
    for bins, found, absent, false, exact in (
        (13, 88, 90, 18, 155),
        (127, 90, 90, 728, 7),
    ):
        panel = grouped(rows("blind_trials"), bins=bins)
        assert len(panel) == 180
        assert sum(int(r["found"]) for r in panel if float(r["weight"]) == 0.4) == found
        assert (
            sum(int(r["marked_absent"]) for r in panel if not float(r["weight"]))
            == absent
        )
        assert (
            sum(int(r["false_calls"]) for r in panel) == false
            and sum(int(r["exact_map"]) for r in panel) == exact
        )
    for fname, mode in (("pair_finer", 0), ("pair_drift_panel", 1)):
        candidates = grouped(rows(fname), span=0.2, matched=mode)
        assert len(candidates) == 36 and all(
            float(r["each_error_bound"]) < 0.1 for r in candidates
        )
        if mode:
            assert isclose(
                max(float(r["required_days"]) for r in candidates), 2.986666666666667
            )
    for table, total, results in (
        ("block_summary", 400, [67, 390]),
        ("raw_summary", 64, [11, 61]),
    ):
        rr = grouped(rows(table), profile="ramp", change=0.3)
        assert [
            int(grouped(rr, schedule=s)[0]["exact"]) for s in ("blocked", "interleaved")
        ] == results
        assert all(int(r["trials"]) == total for r in rr)
    assert all(
        float(r["alt_radius"]) < float(r["sampling_radius_lower"])
        for r in rows("original_alternatives")
    )
    print(
        "Verified nine manuscript table rows, paired graph losses, constant-power controls, drift diagnostics, and archived tests."
    )


if __name__ == "__main__":
    main()
