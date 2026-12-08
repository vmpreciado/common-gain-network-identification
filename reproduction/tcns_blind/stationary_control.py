"""Fixed-power control on the same graphs and innovations as the drift benchmark.

The original control used 12 nodes. The first-reader revision repeated the same
13-bin, full-budget experiment for the other two network sizes.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib

import numpy as np
from bound_study.model import Z, efficient_information
from gain_study.inference import fit_spectra
from record_only.simulation import topology
from validate_reconstruction import LEAK
from .analysis import (RESULTS, Cell, graph_metrics, intervals, matched, read_csv,
                       thresholds, weights, write_csv)
from .experiment import FAMILIES, HERE, SPLITS, SPANS
from .recordings import simulate


N = 12
FITS = HERE / "stationary_fits"


def fit_dir(n):
    return FITS if n == 12 else FITS / str(n)


def run(job, n=N):
    family, seed, span = job
    path = fit_dir(n)/f"{family}_{seed}_s{span}.npz"
    if path.exists():
        return
    g, _ = topology(n, seed, family, 1, .4)
    gains = .9 + span/100*np.array([-.5,0.,.5])
    draws = [6251207,n,FAMILIES.index(family),seed,span]
    s, k = simulate(g, gains, (20//span)**2, draws, drift=0.)[-1]
    fit = fit_spectra(s,np.full(3,k),gains,Z,stability_limit=LEAK,information_fn=efficient_information)
    z = np.zeros_like(g)
    off = ~np.eye(n,dtype=bool)
    ok = bool(fit.converged and np.all(fit.standard_errors[off]>0))
    if ok:
        z[off] = fit.weights[off]/fit.standard_errors[off]
        ok = bool(np.isfinite(z).all())
    with path.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f, scores=(z if ok else np.zeros_like(z)).astype(np.float32), converged=ok)
    path.with_suffix(".partial").replace(path)


def panel(split,span,n=N):
    absent, weak, true_min, marked, status = [], [], [], [], []
    for family in FAMILIES:
        for seed in SPLITS[split]:
            graph, edge = topology(n, seed, family, 1, .4)
            with np.load(fit_dir(n)/f"{family}_{seed}_s{span}.npz") as f:
                z = f["scores"]
                status.append(bool(f["converged"]))
            null = (graph == 0) & ~np.eye(n,dtype=bool)
            absent.append(np.sort(abs(z[null])))
            weak.append(np.sort(z[graph == .4]))
            true_min.append(np.min(z[graph > 0]))
            marked.append(z[tuple(edge[0])])
    a = np.asarray(absent)
    return Cell(a,np.asarray(weak),a[:,-1],np.asarray(true_min),np.asarray(marked),np.asarray(status))


def main(workers, n=N):
    fit_dir(n).mkdir(parents=True, exist_ok=True)
    suffix = "" if n == 12 else f"_n{n}"
    def result_file(stem):
        return f"stationary_{stem}{suffix}.csv"
    RESULTS.mkdir(exist_ok=True)
    draws = weights(np.random.default_rng(87199),80)
    outcomes, paired, graphs = [], {}, []
    for split in SPLITS:
        jobs = [(f, seed, s) for seed in SPLITS[split] for f in FAMILIES for s in SPANS]
        with ProcessPoolExecutor(workers) as pool:
            for _ in pool.map(partial(run,n=n),jobs):
                pass
        if split == "calibration":
            rows = []
            for span in SPANS:
                graph,edge,_ = thresholds(panel(split,span,n),n)
                rows.append(dict(n=n,span=span,family_cut=graph,edge_cut=edge))
            write_csv(result_file("calibration"),rows)
            path = RESULTS/result_file("calibration")
            path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest()+"  "+path.name+"\n")
            print("Stationary control calibration frozen.",flush=True)
        else:
            limits = {int(r["span"]):r for r in read_csv(result_file("calibration"))}
            for s in SPANS:
                c = panel(split,s,n)
                row = dict(n=n,span=s,graphs=len(c.max_false),converged=int(c.converged.sum()))
                for short, col in (("FW","family_cut"),("PE","edge_cut")):
                    for k,v in graph_metrics(c,float(limits[s][col])).items():
                        row[short+"_"+k] = v.mean()
                for label,fw in (("roc_graph",True),("roc_edge",False)):
                    val, risk = matched(c,np.ones((1,80),int),fw)
                    row[label], row[label+"_risk"] = val[0], risk[0]
                    paired[s,label], _ = matched(c,draws,fw)
                    row[label+"_lo"],row[label+"_hi"] = intervals(paired[s,label])
                decisions = graph_metrics(c, float(limits[s]["family_cut"]))
                for j, (family, seed) in enumerate((f, g) for f in FAMILIES for g in SPLITS[split]):
                    graphs.append(dict(n=n, span=s, family=family, graph_id=seed,
                                       exact=int(decisions["exact"][j]), false_edge=int(decisions["fwer"][j])))
                outcomes.append(row)
    write_csv(result_file("control"),outcomes)
    write_csv(result_file("graphs"),graphs)
    diffs = []
    for a,b in ((20,10),(10,5),(20,5)):
        for metric in ("roc_graph","roc_edge"):
            delta = paired[b,metric]-paired[a,metric]
            lo,hi = intervals(delta)
            diffs.append(dict(from_span=a,to_span=b,metric=metric,
                         difference=outcomes[SPANS.index(b)][metric]-outcomes[SPANS.index(a)][metric],
                         lower95=lo,upper95=hi))
    write_csv(result_file("changes"),diffs)
    print("Completed all 480 stationary control recordings.",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--nodes",type=int,choices=(12,20,32),default=12)
    args = parser.parse_args()
    main(args.workers, args.nodes)
