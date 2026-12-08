"""Simulate new networks and fit the three frozen output-only estimators."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time

import numpy as np

from bound_study.model import BINS, Z, efficient_information
from gain_study.inference import fit_spectra
from record_only.simulation import topology
from validate_reconstruction import DT, LEAK
from .recordings import simulate, offsets


HERE = Path(__file__).resolve().parent
STORE = HERE / "fits"
SIZES = (12,20,32)
FAMILIES = ("regular","uneven")
SPLITS = {"calibration": range(41000,41040), "evaluation": range(61000,61040)}
SPANS = (20,10,5)
METHODS = ("13 bins","1 bin","Bilinear lag")


def bilinear(spectra, count, gains):
    """OLS on the real band-limited traces and their circular one-sample increments.

    Parseval's identity evaluates the two time-domain normal equations from exactly
    the same retained data as the spectral fits. A residual-based working score is
    calibrated on independent graphs. No white-noise inference is assumed.
    """
    n = spectra.shape[-1]
    gain_scale = np.ptp(gains)/2
    v = (gains-gains[1])/gain_scale
    derivative = np.expm1(1j * Z.imag * DT)/DT
    xx = spectra.real.sum(axis=0)
    dx = (derivative[:,None,None,None]*spectra).real.sum(axis=0)
    var = (abs(derivative)[:,None,None,None]**2*spectra).real.sum(axis=(0,1))
    x0, x1, x2 = (np.einsum("r,rij->ij",v**k,xx) for k in range(3))
    gram = np.block([[x0,x1],[x1,x2]])
    xy = np.column_stack((dx.sum(axis=0),np.einsum("r,rij->ij",v,dx)))
    inv = np.linalg.inv(gram)
    theta = xy @ inv
    residual = np.diag(var - theta @ xy.T)
    se = np.sqrt(residual[:,None]*np.diag(inv)[None,n:]/count)
    return theta[:,n:]/se


def fit_outputs(spectra, count, gains):
    n = spectra.shape[-1]
    scores = np.zeros((3,n,n))
    converged = np.zeros(3, bool)
    for m,bins in enumerate((slice(None),slice(0,1))):
        try:
            fit=fit_spectra(spectra[bins], np.full(3,count), gains, Z[bins],
                            stability_limit=LEAK, information_fn=efficient_information)
            if fit.converged and np.all(fit.standard_errors[~np.eye(n,dtype=bool)]>0):
                np.divide(fit.weights,fit.standard_errors,out=scores[m],where=fit.standard_errors>0)
                converged[m]=np.isfinite(scores[m]).all()
        except (FloatingPointError,np.linalg.LinAlgError):
            pass
        if not converged[m]:
            scores[m]=0.
    scores[2]=bilinear(spectra,count,gains)
    np.fill_diagonal(scores[2],0.)
    converged[2]=np.isfinite(scores[2]).all()
    if not converged[2]:
        scores[2]=0.
    return scores,converged


def output_path(n,family,seed,span):
    return STORE / f"n{n}_{family}_{seed}_s{span}.npz"


def run_job(job):
    n,family,seed,span=job
    path=output_path(*job)
    if path.exists():
        return
    graph,_=topology(n,seed,family,1,.4)
    gains=.90+(span/100)*np.array([-.5,0.,.5])
    seed_seq=[6251207,n,FAMILIES.index(family),seed,span]
    records=simulate(graph,gains,(20//span)**2,seed_seq)
    scores,converged=zip(*(fit_outputs(s,count,gains) for s,count in records))
    cycles,_=offsets(n)
    payload=dict(scores=np.asarray(scores,dtype=np.float32), converged=np.asarray(converged),
                 per_gain=np.array([k for _,k in records]),gains=gains,
                 cycles=cycles*(20//span)**2)
    # One independently reproducible example spectrum per size, family and span.
    if seed==61000:
        payload["observed_spectra"]=np.stack([s for s,_ in records])
    temporary=path.with_suffix(".partial")
    with temporary.open("wb") as f:
        np.savez_compressed(f,**payload)
    temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=[*SPLITS,"both"],default="both")
    parser.add_argument("--workers",type=int,default=7)
    args=parser.parse_args()
    STORE.mkdir(exist_ok=True)
    split_names=SPLITS if args.split=="both" else [args.split]
    jobs=[(n,family,seed,span) for split in split_names for seed in SPLITS[split]
          for n in SIZES for family in FAMILIES for span in SPANS
          if not output_path(n,family,seed,span).exists()]
    print(f"{len(jobs)} remaining recordings",flush=True)
    start=time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        futures={pool.submit(run_job,job):job for job in jobs}
        for j,fut in enumerate(as_completed(futures),1):
            try:
                fut.result()
            except Exception as e:
                raise RuntimeError(f"Failed recording {futures[fut]}") from e
            if j % 24 == 0 or j==len(jobs):
                print(f"{j}/{len(jobs)} recordings, {time.monotonic()-start:.0f} s",flush=True)


if __name__=="__main__":
    main()
