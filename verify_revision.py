"""Verify the first-reader controls against individual outcomes and packaged evidence."""

import hashlib
import importlib.util
import math
from pathlib import Path
import summarize_controls as controls

ROOT = Path(__file__).resolve().parent
EV = ROOT / "evidence"


def main():
    protocol = (EV / "blind_protocol.md").read_bytes()
    assert (
        hashlib.sha256(protocol).hexdigest()
        == "e25d0acd61e99c520da39d5d09da5dea1f843ac198492aa5711ddb3f61e0adfc"
    )
    for n in (20, 32):
        f = EV / f"stationary_calibration_n{n}.csv"
        assert (
            hashlib.sha256(f.read_bytes()).hexdigest()
            == f.with_suffix(".sha256").read_text().split()[0]
        )
    ideal = controls.data("ideal_scaling")
    assert len(ideal) == 1440 and sum(int(r["converged"]) for r in ideal) == 1436
    for k, expected in zip((32, 128, 512), ((6, 3, 2), (38, 27, 37), (130, 127, 123))):
        for s, want in zip(controls.SPANS, expected):
            rows = controls.subset(ideal, span=s, base_count=k)
            assert len(rows) == 160 and sum(int(r["exact"]) for r in rows) == want
            assert all(
                int(r["vectors_per_gain_frequency"]) == k * (20 // s) ** 2 for r in rows
            )
    sensitivity = controls.data("ideal_sensitivity")
    assert len(sensitivity) == 3840
    for s, want in zip(controls.SPANS, (146, 154, 147)):
        rows = controls.subset(sensitivity, span=s, condition="endpoints")
        assert sum(int(r["exact"]) for r in rows) == want
        base = controls.subset(sensitivity, span=s, condition="reference")
        orig = controls.subset(ideal, span=s, base_count=512)
        assert all(
            (a["exact"], a["converged"]) == (b["exact"], b["converged"])
            and abs(float(a["rmse"]) - float(b["rmse"])) < 1e-6
            for a, b in zip(base, orig)
        )
        assert int(rows[0]["total_vectors_per_bin"]) == int(
            base[0]["total_vectors_per_bin"]
        )
    full = controls.data("schedule_full")
    first = controls.data("schedule_control")
    original = controls.data("population_drift_diagnostic")
    assert len(full) == 648 and all(int(r["converged"]) for r in full)
    key = lambda r: (r["n"], r["family"], r["graph_id"], r["span"], r["scenario"])
    index = {key(r): r for r in full}
    for r in first:
        assert abs(float(index[key(r)]["edge_max"]) - float(r["edge_max"])) < 1e-10
    for r in original:
        condition = "constant" if float(r["rate"]) == 0 else "fixed"
        k = (r["n"], r["family"], r["graph_id"], r["span"], condition)
        assert abs(float(index[k]["edge_max"]) - float(r["max_abs_null"])) < 1e-10
    assert len(controls.data("prefixes")) == 1920
    assert len(controls.data("diagnostics")) == 1200
    assert len(controls.data("drift_sweep")) == 1280
    bs = controls.data("cycle_bootstrap")
    assert len(bs) == 16 and all(
        r["usable"] == "199" and r["fit_converged"] == "1" for r in bs
    )
    wc = EV / "witness"
    spec = importlib.util.spec_from_file_location(
        "witness_verification", wc / "verify_witness.py"
    )
    witness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(witness)
    (verified,) = witness.check(wc / "recordings", wc / "alternatives")
    (recorded,) = controls.data("witness/verified")
    for key_ in (
        "weight",
        "r1",
        "r2",
        "gain080",
        "gain090",
        "gain100",
        "pooled",
        "stability_upper",
    ):
        assert math.isclose(float(verified[key_]), float(recorded[key_]), rel_tol=1e-9)
    assert (
        verified["source"] == 9
        and verified["target"] == 20
        and verified["weight"] == 0.405
    )
    assert (ROOT / "controls_tables.tex").read_text() == controls.render_tables()
    print(
        "Verified first-reader experiments, reference controls, table regeneration and the full competing graph."
    )


if __name__ == "__main__":
    main()
