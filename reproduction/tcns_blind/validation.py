"""Check the operating-point implementation and independently audit the finished study."""
import hashlib

import numpy as np
from scipy.optimize import brentq
from scipy.special import kl_div

from record_only.simulation import topology
from .analysis import (EDGE_RATE, GRAPH_RATE, RESULTS, Cell, matched, read_csv,
                       threshold_draws, weighted_tail, write_csv)
from .experiment import FAMILIES, METHODS, SIZES, SPANS, SPLITS, output_path
from .recordings import offsets


def order_statistic_check():
    rng = np.random.default_rng(62024)
    null = np.sort(rng.integers(1, 40, size=(80, 25)).astype(float) / 9, axis=1)
    weak = np.sort(rng.normal(4, .7, (80, 7)), axis=1)
    cell = Cell(null, weak, null[:, -1], weak[:, 0], weak[:, 1], np.ones(80, bool))
    w = rng.multinomial(80, np.full(80, 1 / 80), size=17)
    for graphwise, p in ((True, GRAPH_RATE), (False, EDGE_RATE)):
        v = cell.max_false[:, None] if graphwise else null
        rank = int(p * 80 * v.shape[1]) + 1
        cuts = threshold_draws(v, w, rank)
        score, risk = matched(cell, w, graphwise)
        tail = weighted_tail(v, cuts, w, "right")
        for j, weights in enumerate(w):
            ids = np.repeat(np.arange(80), weights)
            expanded = v[ids].ravel()
            cut = np.sort(expanded)[-rank]
            assert cuts[j] == cut
            strict, inclusive = np.mean(expanded > cut), np.mean(expanded >= cut)
            np.testing.assert_allclose(tail[j], strict)
            mix = (p - strict) / (inclusive - strict)
            if graphwise:
                a = np.mean((weak[ids, 0] > cut) & (cell.max_false[ids] <= cut))
                b = np.mean((weak[ids, 0] >= cut) & (cell.max_false[ids] < cut))
            else:
                a = np.mean(weak[ids] > cut)
                b = np.mean(weak[ids] >= cut)
            np.testing.assert_allclose([score[j], risk[j]], [(1-mix)*a + mix*b, p])
    zero = np.zeros_like(null)
    abstain = Cell(zero, weak*0, zero[:, 0], zero[:, 0], zero[:, 0], np.zeros(80, bool))
    for mode in (False, True):
        assert not np.any(matched(abstain, w, mode))


def upper_mean_loss(loss, alpha=.05):
    """One-sided Chernoff bound for the mean of independent [0,1] graph losses.

    The Bernoulli exponential-moment bound and concavity over individual means
    apply to the fixed balanced family allocation. Conditioning on calibration
    leaves the held-out graphs independent. No independence of edges is used.
    """
    x = np.mean(loss)
    if x == 0:
        return -np.expm1(np.log(alpha) / len(loss))
    if x == 1:
        return 1.
    cost = -np.log(alpha) / len(loss)
    return brentq(lambda u: kl_div(x, u) + kl_div(1-x, 1-u) - cost,
                  x, np.nextafter(1., 0.))


def audit():
    cal_file = RESULTS / "calibration.csv"
    assert hashlib.sha256(cal_file.read_bytes()).hexdigest() == cal_file.with_suffix(".sha256").read_text().split()[0]
    limits = {(int(r["n"]), int(r["span"]), int(r["budget"]), r["method"]): r
              for r in read_csv("calibration.csv")}
    summary = {(int(r["n"]), int(r["span"]), int(r["budget"]), r["method"]): r
               for r in read_csv("operating_points.csv")}
    assert len(limits) == len(summary) == 81
    assert len(read_csv("heldout_full_budget.csv")) == 2160
    cuts_used, paired, main = {}, {}, []
    seen = set()
    for n in SIZES:
        base, dwell = offsets(n)
        metadata = {}
        for split in SPLITS:
            for family in FAMILIES:
                for seed in SPLITS[split]:
                    g, _ = topology(n, seed, family, 1, .4)
                    digest = hashlib.sha256(g.tobytes()).digest()
                    assert digest not in seen
                    seen.add(digest)
                    metadata[family, seed] = g
        for span in SPANS:
            factor = (20 // span)**2
            decisions = []
            for split in SPLITS:
                extrema, all_null = [], []
                for family in FAMILIES:
                    for seed in SPLITS[split]:
                        graph = metadata[family, seed]
                        null = (graph == 0) & ~np.eye(n, dtype=bool)
                        with np.load(output_path(n, family, seed, span)) as fit:
                            scores = fit["scores"]
                            assert np.isfinite(scores).all()
                            assert np.all(scores[np.logical_not(fit["converged"])] == 0.)
                            np.testing.assert_array_equal(fit["per_gain"], 3 * base * (dwell-2) * factor)
                            np.testing.assert_allclose(fit["gains"], .9 + span/100*np.array([-.5,0,.5]))
                            z = scores[-1, 0]
                        absnull = abs(z[null])
                        if split == "calibration":
                            extrema.append(absnull.max())
                            all_null.extend(absnull)
                        else:
                            fw, pe = cuts_used[n, span]
                            chosen = np.sign(z).astype(int) * (abs(z) > fw)
                            weak_score = z[graph == .4]
                            decisions.append([np.array_equal(chosen, np.sign(graph)),
                                              np.any(absnull > fw), np.mean(weak_score > pe),
                                              np.mean(absnull > pe)])
                if split == "calibration":
                    thresholds = (np.sort(extrema)[76], np.quantile(all_null, .999, method="higher"))
                    row = limits[n, span, 2, METHODS[0]]
                    np.testing.assert_equal(thresholds, [float(row["family_cut"]),float(row["edge_cut"])])
                    cuts_used[n, span] = thresholds
            row = summary[n, span, 2, METHODS[0]]
            paired[n, span] = np.array(decisions)
            keys = ["FW_exact","FW_fwer","PE_recall","PE_fpr"]
            np.testing.assert_allclose(np.mean(decisions,axis=0), [float(row[k]) for k in keys],atol=1e-13)
            np.testing.assert_allclose([float(row[k]) for k in ("roc_graph_risk","roc_edge_risk")],
                                       [GRAPH_RATE, EDGE_RATE],atol=1e-13)
            fields = ["n","span","calendar_days","per_gain_windows","graphs","fits_converged",
                      "FW_exact","FW_fwer","roc_graph","PE_recall","PE_fpr","roc_edge",
                      "FW_exact_lo","FW_exact_hi","roc_graph_lo","roc_graph_hi","roc_edge_lo","roc_edge_hi"]
            main.append({k:row[k] for k in fields})
    assert len(seen) == 480
    write_csv("primary_full_budget.csv",main)
    contrasts = []
    for n in SIZES:
        for a, b in ((20,10),(10,5),(20,5)):
            for k,label in ((0,"FW_exact"),(2,"PE_recall")):
                d = paired[n,a][:,k] - paired[n,b][:,k]
                loss = np.maximum(d, 0)
                contrasts.append(dict(n=n,from_span=a,to_span=b,metric=label,
                                 mean_recovery_change=-d.mean(), mean_positive_loss=loss.mean(),
                                 upper95_expected_decline=upper_mean_loss(loss)))
    write_csv("conservative_paired_losses.csv",contrasts)
    print("Verified all 1,440 files, 480 unique graphs, 81 operating points and matched-risk calculations.")


if __name__ == "__main__":
    import sys
    order_statistic_check()
    print("Weighted order statistics, ties and abstentions agree with brute-force checks.")
    if "--audit" in sys.argv:
        audit()
