"""Calibrate with separate graphs, score held-out graphs and compare matched operating points."""
import argparse
import csv
import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from record_only.simulation import topology
from .experiment import HERE, SIZES, FAMILIES, SPANS, METHODS, SPLITS, output_path
from .recordings import offsets


GRAPH_RATE = .05
EDGE_RATE = .001
BOOTS = 2500
RESULTS = HERE / "results"


def write_csv(name, rows):
    dest = RESULTS / name
    temp = dest.with_suffix(".partial")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(dest)


def read_csv(name):
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


@dataclass
class Cell:
    absent: np.ndarray
    edges040: np.ndarray
    max_false: np.ndarray
    min_true: np.ndarray
    marked: np.ndarray
    converged: np.ndarray


def load_panel(split, n, span):
    absent, edges, truth_min, marked, status = [], [], [], [], []
    for family in FAMILIES:
        for seed in SPLITS[split]:
            graph, selected = topology(n, seed, family, 1, .4)
            with np.load(output_path(n, family, seed, span)) as data:
                score = data["scores"]
                status.append(data["converged"])
                assert np.isfinite(score).all()
            null = (graph == 0) & ~np.eye(n,dtype=bool)
            assert null.sum() == n*(n-3) and (graph == .4).sum() == n
            absent.append(np.sort(abs(score[...,null]),axis=-1))
            edges.append(np.sort(score[...,graph == .4],axis=-1))
            truth_min.append(np.min(score[...,graph > 0],axis=-1))
            i,j = selected[0]
            marked.append(score[...,i,j])
    absent, edges, truth_min, marked, status = map(np.stack,(absent,edges,truth_min,marked,status))
    return {(b,m):Cell(absent[:,b,m],edges[:,b,m],absent[:,b,m,-1],truth_min[:,b,m],
                       marked[:,b,m],status[:,b,m]) for b in range(3) for m in range(3)}


def thresholds(cell, n):
    count = len(cell.max_false)
    rank = int(np.ceil((count+1)*(1-GRAPH_RATE)))
    return (float(np.sort(cell.max_false)[rank-1]),
            float(np.quantile(cell.absent,1-EDGE_RATE,method="higher")),
            norm.isf(GRAPH_RATE/(2*n*(n-1))))


def graph_metrics(cell, critical):
    return dict(exact=(cell.min_true>critical) & (cell.max_false<=critical),
                fwer=cell.max_false>critical,
                fpr=(cell.absent>critical).mean(1),
                recall=(cell.edges040>critical).mean(1),
                marked=cell.marked>critical)


def calibrate():
    rows=[]
    for n in SIZES:
        for s in SPANS:
            panel=load_panel("calibration",n,s)
            for (b,m),cell in panel.items():
                graph,edge,nominal=thresholds(cell,n)
                rows.append(dict(n=n,span=s,budget=b,method=METHODS[m],family_cut=graph,
                                 edge_cut=edge,nominal_cut=nominal,converged=int(cell.converged.sum()),
                                 calibration_graphs=len(cell.max_false)))
    write_csv("calibration.csv",rows)
    csv_path = RESULTS / "calibration.csv"
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    csv_path.with_suffix(".sha256").write_text(f"{digest}  calibration.csv\n")


def weights(rng, n):
    # Graph identifiers are in family-major order. Resample both strata independently.
    return np.column_stack([rng.multinomial(n//2,np.full(n//2,2/n),size=BOOTS)
                            for _ in range(2)])


def intervals(array):
    return np.quantile(array,[.025,.975])


def threshold_draws(values, ws, descending_rank):
    """Weighted tail order statistic; extend the inspected tail when needed."""
    if values.ndim==1:
        values=values[:,None]
    width=values.shape[1]
    order=np.argsort(-values.ravel(),kind="stable")
    ranks=values.ravel()[order]
    owners=order//width
    out=np.empty(len(ws),float)
    for start in range(0,len(ws),96):
        w=ws[start:start+96]
        length=min(len(order),max(32,3*descending_rank))
        while True:
            cum=np.cumsum(w[:,owners[:length]],axis=1)
            found=cum>=descending_rank
            if found[:,-1].all():
                break
            length=min(len(order),length*2)
        out[start:start+len(w)]=ranks[found.argmax(axis=1)]
    return out


def weighted_tail(sorted_values,cuts,ws,side):
    width=sorted_values.shape[1]
    total=np.zeros(len(ws),float)
    for j,v in enumerate(sorted_values):
        total+=ws[:,j]*(width-np.searchsorted(v,cuts,side=side))
    return total/(width*ws.sum(axis=1))


def fixed_draws(cell, cuts, ws, metric):
    dim=ws.sum(axis=1)
    if metric=="exact":
        return np.sum(ws*((cell.min_true[None,:]>cuts[:,None]) & (cell.max_false[None,:]<=cuts[:,None])),axis=1)/dim
    if metric=="fwer":
        return np.sum(ws*(cell.max_false[None,:]>cuts[:,None]),axis=1)/dim
    if metric=="marked":
        return np.sum(ws*(cell.marked[None,:]>cuts[:,None]),axis=1)/dim
    return weighted_tail(cell.edges040 if metric=="recall" else cell.absent,cuts,ws,"right")


def matched(cell, ws, familywise):
    """Empirical operating characteristic at a common achieved false-edge risk.

    Randomize between strict and inclusive threshold decisions at a tied boundary.
    Positive thresholds preserve fit abstentions. If everything abstains the target
    is unattainable and the zero-called recovery is reported with the achieved risk.
    """
    values=cell.max_false[:,None] if familywise else cell.absent
    p=GRAPH_RATE if familywise else EDGE_RATE
    rank=int(np.floor(ws[0].sum()*values.shape[1]*p))+1
    cuts=threshold_draws(values,ws,rank)
    if familywise:
        dim=ws.sum(axis=1)
        greater=np.sum(ws*(cell.max_false[None,:]>cuts[:,None]),axis=1)/dim
        inclusive=np.sum(ws*(cell.max_false[None,:]>=cuts[:,None]),axis=1)/dim
        strict=fixed_draws(cell,cuts,ws,"exact")
        loose=np.sum(ws*((cell.min_true[None,:]>=cuts[:,None]) & (cell.max_false[None,:]<cuts[:,None])),axis=1)/dim
    else:
        greater=weighted_tail(values,cuts,ws,"right")
        inclusive=weighted_tail(values,cuts,ws,"left")
        strict=weighted_tail(cell.edges040,cuts,ws,"right")
        loose=weighted_tail(cell.edges040,cuts,ws,"left")
    at_boundary=inclusive-greater
    mix=np.divide(p-greater,at_boundary,out=np.zeros_like(greater),where=(at_boundary>0)&(cuts>0))
    mix=np.clip(mix,0,1)
    return (1-mix)*strict+mix*loose, greater+mix*at_boundary


def evaluate():
    csv_path = RESULTS / "calibration.csv"
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    if digest != csv_path.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Calibration file differs from the frozen operating thresholds")
    operating={(int(r["n"]),int(r["span"]),int(r["budget"]),r["method"]):r for r in read_csv("calibration.csv")}
    curves,graphs,changes,by_family=[],[],[],[]
    rng=np.random.default_rng(705218)
    for n in SIZES:
        cal_w=weights(rng,80); test_w=weights(rng,80)
        base,dwell=offsets(n)
        points={}; distributions={}
        for s in SPANS:
            cal=load_panel("calibration",n,s)
            ev=load_panel("evaluation",n,s)
            factor=(20//s)**2
            for (b,m),cell in ev.items():
                meta=dict(n=n,span=s,budget=b,normalized_budget=base[b]/base[-1],method=METHODS[m])
                frozen=operating[(n,s,b,METHODS[m])]
                row={**meta,"calendar_days":base[b]*factor*9*dwell*64/86400,
                     "per_gain_windows":base[b]*factor*3*(dwell-2),"graphs":80,
                     "fits_converged":int(cell.converged.sum())}
                decisions={}
                for fam in FAMILIES:
                    sl=slice(0,40) if fam==FAMILIES[0] else slice(40,80)
                    by_family.append({**meta,"family":fam, "graphs":40,
                        **{k:np.mean(v[sl]) for k,v in graph_metrics(cell,float(frozen["family_cut"])).items()}})
                for rule,col in (("FW","family_cut"),("PE","edge_cut"),("nom","nominal_cut")):
                    metrics=graph_metrics(cell,float(frozen[col]))
                    decisions[rule]=metrics
                    for k,v in metrics.items():
                        label=rule+"_"+k
                        row[label]=v.mean()
                        if rule=="FW" or (rule=="PE" and k in ("fpr","recall")):
                            boots=(test_w@v)/80
                            row[label+"_lo"],row[label+"_hi"]=intervals(boots)
                for name,fw in (("roc_graph",True),("roc_edge",False)):
                    result,risk=matched(cell,np.ones((1,80),int),fw)
                    row[name]=result[0];row[name+"_risk"]=risk[0]
                if b==2:
                    for j in range(80):
                        fam=FAMILIES[j//40];seed=SPLITS["evaluation"][j%40]
                        graphs.append({**meta,"family":fam,"graph_id":seed,"converged":int(cell.converged[j]),
                             **{rule+"_"+k:float(v[j]) for rule in ("FW","PE") for k,v in decisions[rule].items()}})
                    if m==0:
                        c=cal[b,m]
                        fw_cut=threshold_draws(c.max_false,cal_w,4)  # ascending order 77 of 80
                        num=c.absent.size
                        pe_rank=num-int(np.ceil((num-1)*(1-EDGE_RATE)))
                        pe_cut=threshold_draws(c.absent,cal_w,pe_rank)
                        for label,metric,cuts in (("FW_exact","exact",fw_cut),("FW_fwer","fwer",fw_cut),
                              ("PE_recall","recall",pe_cut),("PE_fpr","fpr",pe_cut)):
                            conditional=test_w@decisions[label.split("_")[0]][metric]/80
                            both=fixed_draws(cell,cuts,test_w,metric)
                            distributions[(s,label,"frozen thresholds")]=conditional
                            distributions[(s,label,"recalibrated")]=both
                            row[label+"_recal_lo"],row[label+"_recal_hi"]=intervals(both)
                        for name,fw in (("roc_graph",True),("roc_edge",False)):
                            boot,_=matched(cell,test_w,fw)
                            distributions[(s,name,"matched held-out risk")]=boot
                            row[name+"_lo"],row[name+"_hi"]=intervals(boot)
                        for label in ("FW_exact","FW_fwer","PE_recall","PE_fpr","roc_graph","roc_edge"):
                            points[(s,label)]=row[label]
                curves.append(row)
        for a,b in ((20,10),(10,5),(20,5)):
            for (s,label,kind),dist in distributions.items():
                if s!=a:continue
                diff=distributions[b,label,kind]-dist
                lo,hi=intervals(diff)
                changes.append(dict(n=n,from_span=a,to_span=b,metric=label,uncertainty=kind,
                                    from_value=points[a,label],to_value=points[b,label],
                                    difference=points[b,label]-points[a,label],lower95=lo,upper95=hi,
                                    lower_one_sided95=np.quantile(diff,.05)))
    # Optional interval columns apply only to the primary full-budget cells.
    keys=dict.fromkeys(k for r in curves for k in r)
    write_csv("operating_points.csv",[{k:r.get(k,"") for k in keys} for r in curves])
    write_csv("paired_differences.csv",changes)
    write_csv("heldout_full_budget.csv",graphs)
    write_csv("by_family.csv",by_family)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["calibrate","evaluate"])
    args=parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    (calibrate if args.stage=="calibrate" else evaluate)()
