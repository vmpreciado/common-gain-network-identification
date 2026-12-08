"""Reproduce the common-gain feasibility study from the project root.

Run python -m gain_study.study and then python -m gain_study.figures.
Use --part to rerun a particular experiment. NumPy and SciPy are required.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import norm

from validate_reconstruction import DT, LEAK, TRUTH
from .inference import fit_spectra, limiting_information, output_spectra, plan_blocks
from .recordings import block_law, mean_block_spectra, measured_spectra, noise_spectra, raw_spectra


HERE = Path(__file__).resolve().parent
WIDTHS = (0.8, 0.4, 0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125)
POSITIONS = np.array([-1.0, -0.5, 0.0])
FRACTIONS = np.full(3, 1/3)
LENGTH = 256
PARTS = ("ideal", "record", "raw", "scaled", "raw_check")
BASE_SEED = 761203


def setup(width, band):
    bins = np.arange(4, 53, 4) if band == "band" else np.array([4])
    omega = 2*np.pi*bins / (LENGTH * DT)
    return 1 + width * POSITIONS, bins, LEAK + 1j*omega, noise_spectra(len(TRUTH), omega)


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def designs():
    rows = []
    for band in ("single", "band"):
        for width in WIDTHS:
            gains, _, z, q = setup(width, band)
            k, info = plan_blocks(TRUTH, gains, z, q)
            limit = sum(limiting_information(TRUTH, zz, qq, POSITIONS, FRACTIONS)
                        for zz, qq in zip(z, q))
            rows.append(dict(band=band, span=width, planned_blocks=k, days=3*k*LENGTH*DT/86400,
                             scaled_blocks=k*width**2,
                             min_info_scaled=np.linalg.eigvalsh(info)[0]/width**2,
                             min_limiting_info=np.linalg.eigvalsh(limit)[0],
                             max_limiting_info=np.linalg.eigvalsh(limit)[-1]))
    write_csv(HERE / "design.csv", rows)
    return {(r["band"], r["span"]): r["planned_blocks"] for r in rows}


def wishart_spectra(roots, k, rng):
    """Exact complex Wishart sufficient statistic for k independent proper Gaussian vectors."""
    n = roots.shape[-1]
    lower = np.tril((rng.standard_normal(roots.shape) + 1j*rng.standard_normal(roots.shape))
                    / np.sqrt(2), k=-1)
    idx = np.arange(n)
    lower[..., idx, idx] = np.sqrt(rng.gamma(k-idx, size=roots.shape[:-2]+(n,)))
    factor = roots @ lower
    return (factor @ factor.conj().swapaxes(-1, -2)) / k


@lru_cache(maxsize=40)
def model(part, width, band, null):
    gains, bins, z, q = setup(width, band)
    graph = np.zeros_like(TRUTH) if null else TRUTH
    if part == "ideal":
        simulator = np.linalg.cholesky(output_spectra(graph, gains, z, q))
    elif part in ("record", "scaled"):
        simulator = [block_law(graph, a, LENGTH, bins) for a in gains]
    else:
        simulator = None
    return gains, bins, z, graph, simulator


def trials(job):
    part, width, band, k, null, start, stop = job
    gains, bins, z, graph, simulator = model(part, width, band, null)
    off = ~np.eye(len(graph), dtype=bool)
    actual = graph != 0
    rows = []
    for trial in range(start, stop):
        seed = [BASE_SEED, PARTS.index(part), int(round(width*1e6)), len(bins), k, int(null), trial]
        rng = np.random.default_rng(seed)
        if part == "ideal":
            spectra = wishart_spectra(simulator, k, rng)
        elif part in ("record", "scaled"):
            spectra = np.stack([measured_spectra(law, k, rng) for law in simulator], axis=1)
        else:
            spectra = np.stack([raw_spectra(graph, a, LENGTH, bins, k, rng) for a in gains], axis=1)
        bands = [(band, len(z))]
        if part == "raw_check":
            bands.append(("single", 1))  # Paired control with precisely the same measured time series.
        for label, count in bands:
            row = dict(part=part, band=label, span=width, blocks=k, null=int(null), trial=trial)
            try:
                fit = fit_spectra(spectra[:count], [k]*len(gains), gains, z[:count], stability_limit=LEAK)
                fp = int((fit.edges & ~actual).sum())
                fn = int((~fit.edges & actual).sum())
                wrong_sign = int((fit.edges & actual & (np.sign(fit.weights) != np.sign(graph))).sum())
                err = np.linalg.norm(fit.weights-graph) / np.linalg.norm(graph) if not null else np.nan
                row.update(ok=int(fit.converged), exact=int(fit.converged and fp+fn+wrong_sign == 0),
                           fp=fp, fn=fn, wrong_sign=wrong_sign, rel_error=err,
                           wald_rms=np.sqrt(np.mean(((fit.weights-graph)[off]/fit.standard_errors[off])**2)))
            except (np.linalg.LinAlgError, FloatingPointError):
                row.update(ok=0, exact=0, fp=np.nan, fn=np.nan, wrong_sign=np.nan,
                           rel_error=np.nan, wald_rms=np.nan)
            rows.append(row)
    return rows


def experiment_grid(part, plans):
    configurations = set()

    def add(band, width, multiples, repeats):
        for m in multiples:
            configurations.add((width, band, max(16, round(plans[band, width]*m)), False, repeats))

    if part == "ideal":
        for width in WIDTHS[1:]:
            add("single", width, (0.5, 1, 2), 160)
        for k in (4096, 16384):
            configurations.add((0.2, "single", k, False, 160))
        for width in (0.4, 0.2, 0.1, 0.05):
            add("band", width, (1,), 160)
        configurations.add((0.2, "single", plans["single", 0.2], True, 160))
    elif part == "record":
        add("single", 0.2, (1, 2), 80)
        for width in (0.4, 0.2, 0.1, 0.05):
            add("band", width, (1,), 100)
        add("band", 0.2, (0.5, 1.5, 2), 100)
        configurations.add((0.2, "band", plans["band", 0.2], True, 100))
    elif part == "raw":
        add("band", 0.2, (1, 2), 40)
    else:
        # First finite-record budget in the calibration grid with a 95% Wilson lower bound >= 90%.
        # Lock this value and the delta^-2 rule for the independent confirmation seeds.
        anchor = 2385
        sample_sizes = ({0.4:160, 0.3:160, 0.2:160, 0.15:160, 0.1:160, 0.075:160, 0.05:160}
                        if part == "scaled" else {0.4:60, 0.2:160, 0.1:60})
        for width, n in sample_sizes.items():
            k = int(np.ceil(round(anchor*(0.2/width)**2, 8)))
            configurations.add((width, "band", k, False, n))
    return sorted(configurations)


def summarize(rows):
    keys = ("part", "band", "span", "blocks", "null")
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    results = []
    for key, sample in groups.items():
        n = len(sample)
        hits = sum(r["exact"] for r in sample)
        p = hits/n
        z = norm.isf(0.025)
        center = (p+z*z/(2*n))/(1+z*z/n)
        half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        valid = [r for r in sample if r["ok"]]
        errors = [r["rel_error"] for r in sample if np.isfinite(r["rel_error"])]
        result = dict(zip(keys, key))
        result.update(trials=n, exact=hits, rate=p, lower95=max(0, center-half), upper95=min(1, center+half),
                      failed=n-len(valid), median_rel_error=np.median(errors) if errors else np.nan,
                      mean_fp=np.mean([r["fp"] for r in valid]) if valid else np.nan,
                      mean_fn=np.mean([r["fn"] for r in valid]) if valid else np.nan,
                      days=3*key[3]*LENGTH*DT/86400)
        results.append(result)
    return sorted(results, key=lambda x: tuple(x[k] for k in keys))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("all", "design", *PARTS), nargs="+", default=["all"])
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    plans = designs()
    if "all" in args.part or "design" in args.part:
        rows = []
        for span in (0.4, 0.2, 0.1, 0.05):
            for band in ("single", "band"):
                gains, bins, z, _ = setup(span, band)
                laws = [block_law(TRUTH, a, LENGTH, bins) for a in gains]
                observed = np.stack([mean_block_spectra(law) for law in laws], axis=1)
                k = plans[band, span]
                fit = fit_spectra(observed, [k]*3, gains, z, stability_limit=LEAK)
                bias = fit.weights-TRUTH
                rows.append(dict(band=band, span=span, blocks=k, converged=int(fit.converged),
                                 relative_bias=np.linalg.norm(bias)/np.linalg.norm(TRUTH),
                                 max_abs_nonedge_bias=np.abs(bias[TRUTH == 0]).max()))
        write_csv(HERE / "window_bias.csv", rows)
    for part in PARTS if "all" in args.part else args.part:
        if part == "design":
            continue
        jobs = []
        for width, band, k, null, n in experiment_grid(part, plans):
            batch = 4 if part in ("raw", "raw_check") else 10
            jobs.extend((part, width, band, k, null, i, min(n, i+batch)) for i in range(0, n, batch))
        with ProcessPoolExecutor(args.workers) as pool:
            rows = [row for group in pool.map(trials, jobs) for row in group]
        write_csv(HERE / f"{part}_trials.csv", rows)
        write_csv(HERE / f"{part}_summary.csv", summarize(rows))
        print(f"{part}: {len(rows)} fits written", flush=True)


if __name__ == "__main__":
    main()
