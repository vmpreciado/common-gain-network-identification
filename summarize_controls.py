"""Tabulate the prospective and retrospective controls from the archived outcomes."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EV = ROOT / "evidence"
SPANS = (20, 10, 5)
SIZES = (12, 20, 32)


def data(stem):
    with (EV / (stem + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def subset(rows, **keys):
    return [r for r in rows if all(str(v) == r[k] for k, v in keys.items())]


def calibrated(rows):
    train = [r for r in rows if int(r["seed"]) < 60000]
    test = [r for r in rows if int(r["seed"]) >= 60000]
    assert len(train) == 80 and len(test) in (80, 160)
    cutoff = sorted(float(r["max_null"]) for r in train)[76]
    exact = sum(float(r["min_true"]) > cutoff >= float(r["max_null"]) for r in test)
    false = sum(float(r["max_null"]) > cutoff for r in test)
    return exact, false


def pair(x):
    return f"{int(x[0])}/{int(x[1])}"


def row(values):
    return " & ".join(map(str, values)) + r" \\"


def tab(headers, lines):
    return "\n".join(
        [
            r"\begin{center}\small",
            r"\begin{tabular}{@{}l" + "r" * (len(headers) - 1) + r"@{}}\toprule",
            row(headers),
            r"\midrule",
            *map(row, lines),
            r"\bottomrule\end{tabular}\end{center}",
        ]
    )


def render_tables():
    prefix = data("prefix_controls")
    others = data("prefixes")
    primary = data("primary_full_budget")
    stat = {
        12: data("stationary_control"),
        20: data("stationary_control_n20"),
        32: data("stationary_control_n32"),
    }
    tables = []
    lines = []
    for n in SIZES:
        for b, label in enumerate(("Quarter", "Half", "Full")):
            cells = []
            for span in SPANS:
                if b == 2:
                    (rr,) = subset(stat[n], span=span)
                    outcome = [
                        round(80 * float(rr[f])) for f in ("FW_exact", "FW_fwer")
                    ]
                elif n == 12:
                    (rr,) = subset(prefix, budget=b, span=span, scenario="constant")
                    outcome = [rr["frozen_exact"], rr["frozen_false"]]
                else:
                    outcome = calibrated(subset(others, n=n, span=span, budget=b))
                cells.append(pair(outcome))
            lines.append([n, label, *cells])
    tables.append(
        r"\newcommand{\StationaryTable}{"
        + tab(["Nodes", "Budget", r"20\%", r"10\%", r"5\%"], lines)
        + "}"
    )
    sweep = data("drift_sweep")
    lines = []
    for name, rate in [
        ("Constant", 0),
        ("0.015/h", 0.015),
        ("0.030/h", 0.03),
        ("0.060/h", 0.06),
    ]:
        cells = []
        for span in SPANS:
            if rate == 0 or (rate == 0.06 * span / 20 and rate != 0.06):
                (r,) = subset(
                    prefix,
                    budget=2,
                    span=span,
                    scenario="constant" if rate == 0 else "scaled",
                )
                val = (r["frozen_exact"], r["frozen_false"])
            elif rate == 0.06:
                (r,) = subset(primary, n=12, span=span)
                val = [round(80 * float(r[f])) for f in ("FW_exact", "FW_fwer")]
            else:
                val = calibrated(
                    subset(
                        sweep,
                        span=span,
                        scenario={0.015: "rate015", 0.03: "rate030"}[rate],
                    )
                )
            cells.append(pair(val))
        lines.append([name, *cells])
    for sc, name in [
        ("external", "External, fixed order"),
        ("external_random", "External, random triads"),
    ]:
        lines.append(
            [
                name,
                "---",
                *[
                    pair(calibrated(subset(sweep, span=s, scenario=sc)))
                    for s in (10, 5)
                ],
            ]
        )
    tables.append(
        r"\newcommand{\DriftTable}{"
        + tab(["History", r"20\%", r"10\%", r"5\%"], lines)
        + "}"
    )
    diag = data("diagnostics")
    lines = []
    for s in SPANS:
        a = subset(diag, span=s, scenario="constant")
        train = [r for r in a if int(r["seed"]) < 60000]
        assert len(train) == 80
        cfit = sorted(float(r["gap"]) for r in train)[76]
        cnull = sorted(float(r["max_null"]) for r in train)[76]
        for sc in ("constant", "fixed"):
            test = [
                r for r in subset(diag, span=s, scenario=sc) if int(r["seed"]) >= 71000
            ]
            assert len(test) == 160 and all(int(r["converged"]) for r in test)
            exact = sum(
                float(r["min_true"]) > cnull >= float(r["max_null"]) for r in test
            )
            false = sum(float(r["max_null"]) > cnull for r in test)
            rej = sum(float(r["gap"]) > cfit for r in test)
            lines.append([str(s) + r"\%", sc.title(), f"{cfit:.4f}", rej, exact, false])
    tables.append(
        r"\newcommand{\DiagnosticTable}{"
        + tab(["Span", "History", r"Gap cutoff", "Rejected", "Exact", "Any FE"], lines)
        + "}"
    )
    sens = data("ideal_sensitivity")
    lines = []
    for cond, label in [
        ("reference", "Three gains"),
        ("endpoints", "Two endpoints"),
        ("noise30", r"Sensor $-30$ dB"),
        ("noise20", r"Sensor $-20$ dB"),
        ("leak_low", r"All leaks $-5\%$"),
        ("leak_high", r"All leaks $+5\%$"),
        ("heteroleak", r"Node leaks $(-5,0,+5)\%$"),
        ("weak", r"Smallest edge 0.20, $4\times$ time"),
    ]:
        rr = []
        for s in SPANS:
            c = subset(sens, span=s, condition=cond)
            assert len(c) == 160
            rr.append(
                pair([sum(int(r[f]) for r in c) for f in ("exact", "false_edge")])
            )
        lines.append([label, *rr])
    tables.append(
        r"\newcommand{\SensitivityTable}{"
        + tab(["Condition", r"20\%", r"10\%", r"5\%"], lines)
        + "}"
    )
    transfers = data("transfer")
    lines = []
    for n in SIZES:
        for source, target in [("regular", "uneven"), ("uneven", "regular")]:
            cells = []
            for s in SPANS:
                (rr,) = subset(transfers, n=n, span=s, training=source, testing=target)
                cells.append(pair([rr["exact"], rr["any_false"]]))
            lines.append([n, source.title() + r" $\to$ " + target, *cells])
    tables.append(
        r"\newcommand{\TransferTable}{"
        + tab(["Nodes", "Calibration to test", r"20\%", r"10\%", r"5\%"], lines)
        + "}"
    )
    content = "\n\n".join(tables) + "\n"
    return content


def main():
    content = render_tables()
    (ROOT / "controls_tables.tex").write_text(content)
    print(content)


if __name__ == "__main__":
    main()
