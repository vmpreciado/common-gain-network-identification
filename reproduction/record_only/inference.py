"""Estimate a directed graph and report weight resolution using outputs and gain labels only."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import t

from bound_study.model import efficient_information
from gain_study.inference import adjoint, fit_spectra


ALPHA = 0.10


def spectra_from_samples(outputs, gain_index, keep, cycle_index, bins, dt, length):
    """Nonoverlapping Hann spectra for complete balanced cycles. Rows of outputs are time samples."""
    y = np.asarray(outputs)
    r, keep, cycle_index = (
        np.asarray(gain_index),
        np.asarray(keep, bool),
        np.asarray(cycle_index),
    )
    if y.ndim != 2 or np.iscomplexobj(y) or not np.all(np.isfinite(y)):
        raise ValueError("outputs must be finite real time-by-node measurements")
    if r.ndim != 1:
        raise ValueError("gain indices must be one-dimensional")
    windows = len(r)
    if (
        y.shape[0] != windows * length
        or keep.shape != (windows,)
        or cycle_index.shape != (windows,)
    ):
        raise ValueError(
            "one gain, retention flag and cycle ID are required per complete window"
        )
    bins = np.asarray(bins)
    if (
        not np.isfinite(dt)
        or dt <= 0
        or length < 3
        or bins.ndim != 1
        or len(bins) == 0
        or not np.issubdtype(bins.dtype, np.integer)
        or np.min(bins) < 1
        or np.max(bins) > (length - 1) // 2
    ):
        raise ValueError(
            "use positive non-Nyquist Fourier bins and a positive sampling interval"
        )
    ids = np.unique(cycle_index)
    control = np.unique(r[keep])
    if len(control) != 3 or not np.array_equal(control, np.arange(3)):
        raise ValueError("gain indices must be 0, 1, 2 for retained windows")
    taper = np.hanning(length + 1)[:-1]
    scale = np.sqrt(dt / (taper @ taper))
    grouped = []
    reference = None
    block = y.reshape(windows, length, y.shape[1])
    for cid in ids:
        by_gain = []
        for level in control:
            ix = np.flatnonzero(keep & (cycle_index == cid) & (r == level))
            reference = len(ix) if reference is None else reference
            if reference < 1 or len(ix) != reference:
                raise ValueError(
                    "the fitted design needs equal positive counts per cycle and gain"
                )
            coeff = (
                scale * np.fft.rfft(block[ix] * taper[None, :, None], axis=1)[:, bins]
            ).transpose(1, 2, 0)
            by_gain.append(coeff @ adjoint(coeff) / len(ix))
        grouped.append(np.stack(by_gain, axis=1))
    return np.stack(grouped), reference


def profile_derivatives(cycles, weights, gains, z):
    """Observed profile Hessian and its gradient derivative along each cycle's measured moments."""
    n = len(weights)
    off = ~np.eye(n, dtype=bool)
    avg = cycles.mean(axis=0)
    m = z[:, None, None, None] * np.eye(n) - gains[None, :, None, None] * weights
    h = np.linalg.inv(m)
    ms = m @ avg
    q = (ms @ adjoint(m)).mean(axis=1)
    precision = np.linalg.inv(q)
    d = (ms * gains[None, :, None, None]).mean(axis=1)
    u = precision @ d
    v = (avg * (gains**2)[None, :, None, None]).mean(axis=1)
    gram = np.einsum(
        "fik,flj->ijkl", precision, v - adjoint(d) @ u, optimize=True
    ) - np.einsum("fil,fkj->ijkl", u, u, optimize=True)
    for r, a in enumerate(gains):
        gram += (a * a / len(gains)) * np.einsum(
            "fjk,fli->ijkl", h[:, r], h[:, r], optimize=True
        )
    gram = 2 * gram.real.reshape(n * n, n * n)[np.ix_(off.ravel(), off.ravel())]
    gradients = []
    for s in cycles:
        meas = m @ (s - avg)
        dq = (meas @ adjoint(m)).mean(axis=1)
        dd = (gains[None, :, None, None] * meas).mean(axis=1)
        gradients.append(2 * (precision @ (dq @ u - dd)).real.sum(axis=0)[off])
    return (gram + gram.T) / 2, np.stack(gradients)


@dataclass
class Estimate:
    weights: np.ndarray
    fisher_se: np.ndarray
    cycle_se: np.ndarray
    wald_sign: np.ndarray
    cycles: int
    converged: bool


def estimate(cycles, windows_per_gain_cycle, gains, z, leak):
    cycles = np.asarray(cycles)
    gains, z = np.asarray(gains), np.asarray(z)
    if cycles.ndim != 5:
        raise ValueError(
            "cycle spectra must have axes cycle, frequency, gain, target, source"
        )
    count, f, levels, n, last = cycles.shape
    if (
        n != last
        or n < 2
        or gains.shape != (3,)
        or z.shape != (f,)
        or len(np.unique(gains)) != 3
        or not np.isfinite(leak)
        or leak <= 0
        or not np.all(np.isfinite(gains))
        or not np.all(np.isfinite(z))
        or count < 4
        or levels != 3
        or len(gains) != levels
        or f != len(z)
        or windows_per_gain_cycle < 1
        or not np.all(np.isfinite(cycles))
    ):
        raise ValueError(
            "invalid spectra, positive window counts or gain/frequency metadata"
        )
    fit = fit_spectra(
        cycles.mean(axis=0),
        np.full(levels, count * windows_per_gain_cycle),
        gains,
        z,
        stability_limit=leak,
        information_fn=efficient_information,
    )
    hessian, grad = profile_derivatives(cycles, fit.weights, gains, z)
    influence = cho_solve(
        cho_factor(hessian, check_finite=False), grad.T, check_finite=False
    ).T
    sd = np.zeros((n, n))
    off = ~np.eye(n, dtype=bool)
    sd[off] = influence.std(axis=0, ddof=1) / np.sqrt(count)
    good = bool(fit.converged and np.all(np.isfinite(sd[off])) and np.all(sd[off] > 0))
    return Estimate(
        fit.weights,
        fit.standard_errors,
        sd,
        np.sign(fit.weights) * fit.edges,
        count,
        good,
    )


def simultaneous(fit, alpha=ALPHA):
    """Cycle-sandwich, nominal simultaneous intervals. Finite-sample coverage is not assumed."""
    n = len(fit.weights)
    c = t.isf(alpha / (2 * n * (n - 1)), fit.cycles - 1)
    lo, hi = fit.weights - c * fit.cycle_se, fit.weights + c * fit.cycle_se
    labels = (lo > 0).astype(int) - (hi < 0).astype(int)
    ambiguous = (labels == 0) & ~np.eye(n, dtype=bool)
    upper = np.max(np.maximum(-lo[ambiguous], hi[ambiguous]), initial=0.0)
    return lo, hi, labels, float(upper)


def validate_candidate(candidate, validation, alpha=ALPHA):
    """Test all discovery signs and upper-bound the largest omitted weight, given a fixed candidate."""
    labels = np.asarray(candidate)
    off = ~np.eye(len(labels), dtype=bool)
    selected = (labels != 0) & off
    omitted = (labels == 0) & off
    critical = t.isf(alpha, validation.cycles - 1)
    sign_ok = validation.converged and np.all(
        labels[selected] * validation.weights[selected]
        > critical * validation.cycle_se[selected]
    )
    resolution = np.max(
        np.abs(validation.weights[omitted]) + critical * validation.cycle_se[omitted],
        initial=0.0,
    )
    return bool(sign_ok), float(resolution)


def candidate_from_record(fit, per_gain_cycle):
    # BIC uses the number of retained multichannel windows, not the number of cycle means.
    total = fit.cycles * 3 * per_gain_cycle
    return np.sign(fit.weights) * (
        np.abs(fit.weights) > np.sqrt(np.log(total)) * fit.fisher_se
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--edges", type=Path, required=True)
    parser.add_argument(
        "--material-weight",
        type=float,
        help="Optional positive weight of scientific interest",
    )
    parser.add_argument(
        "--contiguous-split",
        type=int,
        metavar="CYCLES",
        help="Run a descriptive holdout with consecutive segments after this many cycles",
    )
    args = parser.parse_args()
    if args.material_weight is not None and (
        not np.isfinite(args.material_weight) or args.material_weight <= 0
    ):
        parser.error("--material-weight must be positive")
    candidate = validation = None
    with np.load(args.recording, allow_pickle=False) as record:
        gains, leak = record["gains"], float(record["leak"])
        z = (
            record["z"]
            if "z" in record
            else leak
            + 2j
            * np.pi
            * record["bins"]
            / (float(record["dt"]) * int(record["length"]))
        )
        if "spectra" in record:
            spectra = record["spectra"]
            k = int(record["windows_per_gain_cycle"])
        else:
            spectra, k = spectra_from_samples(
                record["outputs"],
                record["gain_index"],
                record["keep"],
                record["cycle_index"],
                record["bins"],
                float(record["dt"]),
                int(record["length"]),
            )
        fit = estimate(spectra, k, gains, z, leak)
        if not fit.converged:
            raise ValueError("The fit did not pass the convergence and stability check")
        lo, hi, label, resolution = simultaneous(fit)
        contiguous = args.contiguous_split is not None
        if contiguous or "independent_validation" in record:
            split = args.contiguous_split if contiguous else int(record["split_cycle"])
            if not 4 <= split <= len(spectra) - 4:
                raise ValueError(
                    "Discovery and validation each need at least four cycles"
                )
            holdout = (
                spectra[split:] if contiguous else record["independent_validation"]
            )
            if holdout.shape != spectra[split:].shape:
                raise ValueError(
                    "Independent validation must replace the second session at equal cost"
                )
            pilot = estimate(spectra[:split], k, gains, z, leak)
            val = estimate(holdout, k, gains, z, leak)
            candidate = candidate_from_record(pilot, k)
            validation = val
            ok, u = validate_candidate(candidate, val)
            issued = pilot.converged and ok
            label_session = (
                "Contiguous-segment diagnostic"
                if contiguous
                else "Independent-session sign gate"
            )
            print(f"{label_session} {'passed' if issued else 'abstained'}.")
            if contiguous:
                print("Consecutive segments share a boundary state.")
            if issued:
                print(f"Largest omitted absolute weight, nominal upper bound {u:.4f}.")
            else:
                print(f"Validation statistic U = {u:.4f}. No joint assertion issued.")
    with args.edges.open("w", newline="") as out:
        writer = csv.writer(out)
        fields = [
            "source",
            "target",
            "weight",
            "cycle_se",
            "lower",
            "upper",
            "interval_sign",
            "wald_sign",
        ]
        if candidate is not None:
            fields.extend(["pilot_sign", "validation_weight", "validation_cycle_se"])
        if args.material_weight is not None:
            fields.append("material_class")
        writer.writerow(fields)
        classes = {}
        for i, j in zip(*np.where(~np.eye(len(label), dtype=bool))):
            row = [
                j + 1,
                i + 1,
                fit.weights[i, j],
                fit.cycle_se[i, j],
                lo[i, j],
                hi[i, j],
                label[i, j],
                int(fit.wald_sign[i, j]),
            ]
            if candidate is not None:
                row.extend(
                    [
                        int(candidate[i, j]),
                        validation.weights[i, j],
                        validation.cycle_se[i, j],
                    ]
                )
            if args.material_weight is not None:
                b = args.material_weight
                category = (
                    "above_positive"
                    if lo[i, j] > b
                    else (
                        "above_negative"
                        if hi[i, j] < -b
                        else "below" if lo[i, j] > -b and hi[i, j] < b else "unresolved"
                    )
                )
                classes[category] = classes.get(category, 0) + 1
                row.append(category)
            writer.writerow(row)
    print(
        f"Full-record simultaneous diagnostic, largest absolute weight among unselected edges: nominal upper bound {resolution:.4f}."
    )
    if classes:
        print(f"Classification at weight {args.material_weight:g}: {classes}.")
    print("Cycle-based Student calibration is approximate.")


if __name__ == "__main__":
    main()
