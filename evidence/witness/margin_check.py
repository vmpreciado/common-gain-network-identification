"""Replay the witness test with an additional, declared spectral-radius margin."""

import argparse
import csv
from pathlib import Path
import numpy as np

if __package__:
    from .verify_witness import stable, statistic
else:
    from verify_witness import stable, statistic

CAP = 1.10


def certificate(graph, observed, roots):
    # Use the smaller threshold only to certify stability. The measured system
    # still has physical leak 1.2 when evaluating the moment inequalities.
    try:
        upper = stable(graph, max(observed["gains"]), CAP)
    except (ValueError, np.linalg.LinAlgError):
        return None
    scores, _ = statistic(observed, graph, roots)
    if max(scores) < 1:
        return upper, max(scores)
    return None


def alternatives(graph, fitted, i, j):
    yield "original", graph
    # All non-designated entries use only the stored fit or the supplied witness.
    # First reduce the designated coefficient, then shrink toward sparse fits.
    fit = np.maximum(fitted, 0)
    np.fill_diagonal(fit, 0)
    for cut in (0.0, 0.12, 0.22):
        anchor = fit * (fit >= cut)
        for weight in (float(graph[i, j]), 0.405):
            for w in (0.05, 0.15, 0.30, 0.50, 0.75, 1.0):
                candidate = (1 - w) * graph + w * anchor
                candidate[i, j] = weight
                yield f"cut{cut:.2f}_mix{w:.2f}_w{weight:.3f}", candidate
    for scale in (0.98, 0.95, 0.92, 0.89, 0.86, 0.83):
        candidate = scale * graph
        candidate[i, j] = 0.405
        yield f"scale{scale:.2f}", candidate


def replay(cache, graphs, output):
    rows = []
    for path in sorted(cache.glob("*.npz")):
        with np.load(path) as observed, np.load(graphs / path.name) as original:
            g, roots = original["graph"], original["roots"]
            i, j = int(original["target"]), int(original["source"])
            assert observed["omitted"][i, j]
            row = dict(
                tag=path.stem, method="none found", weight="", margin_upper="", score=""
            )
            for label, candidate in alternatives(g, observed["weights"], i, j):
                assert candidate[i, j] > 0.4
                accepted = certificate(candidate, observed, roots)
                if accepted is not None:
                    row.update(
                        method=label,
                        weight=float(candidate[i, j]),
                        margin_upper=accepted[0],
                        score=accepted[1],
                    )
                    break
            rows.append(row)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(
        "Radius-capped feasible graphs:",
        sum(r["method"] != "none found" for r in rows),
        "from",
        len(rows),
        "records",
    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    replay(a.cache, a.graphs, a.output)
