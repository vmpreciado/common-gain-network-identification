"""Independent outward check of feasible physical matrices against every recorded moment."""

import argparse, csv
from pathlib import Path
import numpy as np


def stable(graph, gmax, leak):
    n = len(graph)
    if graph.min() < 0 or np.any(np.diag(graph) != 0):
        raise ValueError("Invalid weight matrix")
    v = np.linalg.solve(np.eye(n) - gmax * graph / leak, np.ones(n))
    w = gmax * (graph @ v)
    err = (4 * n + 32) * np.finfo(float).eps * (1 + np.abs(w) + leak * np.abs(v))
    if np.min(v) <= 0 or np.any(w + err >= leak * v):
        raise ValueError("No positive stability certificate")
    return float(np.max((w + err) / v))


def transition(graph, g, h, leak):
    # Nonnegative Taylor series. Bound roundoff in positive matrix products and truncation in infinity norm.
    n = len(graph)
    P = h * g * graph
    z = np.linalg.norm(P, ord=np.inf) * (1 + 1e-12) + 1e-13
    total = np.eye(n)
    part = np.eye(n)
    scalar = 1.0
    k = 0
    while True:
        k += 1
        part = part @ P / k
        total += part
        scalar *= z / k
        if k + 2 > z:
            tail = scalar * z / (k + 1) / (1 - z / (k + 2))
            if tail < 1e-17:
                break
        if k > 500:
            raise ValueError("Taylor expansion exceeded validated range")
    d = np.exp(-leak * h)
    F = d * total
    gamma = 16 * (n + 6) * (k + 2) * np.finfo(float).eps
    err = d * (tail + gamma * np.exp(z)) + 1e-14 * (1 + np.linalg.norm(F, np.inf))
    return F, err


def statistic(data, graph, roots):
    gains = data["gains"]
    h = float(data["dt"])
    leak = float(data["leak"])
    n = len(graph)
    u, v = roots
    if not (0 <= u <= v <= 1):
        raise ValueError("Roots outside projection region")
    ub_rho = stable(graph, max(gains), leak)
    x = np.array([u * v, -u - v, 1.0, 0])
    y = np.roll(x, 1)
    means = []
    meanerr = []
    vlow = []
    counts = []
    ident = np.eye(n)
    for k, a in enumerate(gains):
        F, ef = transition(graph, a, h, leak)
        D = data[f"D_1_{k}"]
        C = data[f"cov_1_{k}"]
        m = int(data[f"blocks_1_{k}"])
        counts.append(m)
        q = D.shape[1]
        # Four explicit residual coefficient matrices, with no reliance on the search formula.
        L = y[:, None, None] * ident - x[:, None, None] * F
        M = sum(D[t] @ L[t].T for t in range(4))
        V = sum(
            np.sum((L[t] @ C[t, s]) * L[s], axis=1) for t in range(4) for s in range(4)
        )
        gamma = 8 * (m + 128 + 32 * n) * np.finfo(float).eps
        diag = C[np.arange(4), np.arange(4)].diagonal(axis1=-2, axis2=-1)
        raw = np.sqrt(np.maximum(0, diag) / (1 - gamma))
        envelope = sum(
            abs(y[t]) * raw[t] + abs(x[t]) * (np.abs(F) @ raw[t]) for t in range(4)
        )
        edelta = ef * (np.abs(x) @ raw.max(axis=1)) + 1e-13 * (1 + envelope)
        means.append(M)
        meanerr.append(gamma * envelope + edelta)
        vlo = (
            np.maximum(0, np.sqrt(np.maximum(0, V - gamma * envelope**2)) - edelta) ** 2
        )
        if np.any(vlo <= 0):
            raise ValueError("Zero lower residual variance")
        vlow.append(vlo)
    counts = np.array(counts)
    p = counts / counts.sum()

    def pool(items):
        z = np.stack(items)
        return np.concatenate((z, np.tensordot(p, z, axes=1)[None]))

    mean = pool(means)
    err = pool(meanerr)
    var = pool(vlow)
    eta = np.sqrt(2 * np.log(2 * 4 * n * q / 0.1) / np.r_[counts, counts.sum()])
    scores = (np.abs(mean) + err[:, None, :] + 1e-13) / (
        eta[:, None, None] * (1 - 1e-13) * np.sqrt(var[:, None, :]) * (1 - 1e-13)
    )
    return scores.max(axis=(1, 2)), ub_rho


def check(cache, graphs):
    rows = []
    for path in sorted(cache.glob("*.npz")):
        with np.load(path) as d, np.load(graphs / path.name) as w:
            i, j = int(w["target"]), int(w["source"])
            g = w["graph"]
            if not d["omitted"][i, j] or g[i, j] != w["weight"]:
                raise ValueError("Claimed coefficient is not omitted")
            s, rho = statistic(d, g, w["roots"])
            if max(s) >= 1 or max(s) + 1e-9 < float(w["score"]):
                raise ValueError(f"Invalid witness {path.stem}: {max(s)}")
            largest = np.where(d["omitted"], g, -np.inf)
            ii, jj = np.unravel_index(np.argmax(largest), g.shape)
            rows.append(
                dict(
                    strongest=g[ii, jj],
                    strongest_source=jj + 1,
                    strongest_target=ii + 1,
                    tag=path.stem,
                    source=j + 1,
                    target=i + 1,
                    weight=g[i, j],
                    r1=w["roots"][0],
                    r2=w["roots"][1],
                    accepted_score=max(s),
                    gain080=s[0],
                    gain090=s[1],
                    gain100=s[2],
                    pooled=s[3],
                    stability_upper=rho,
                )
            )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--graphs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = check(a.cache, a.graphs)
    with a.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(
        "Verified",
        len(rows),
        "maximum normalized score",
        max(r["accepted_score"] for r in rows),
        flush=True,
    )


if __name__ == "__main__":
    main()
