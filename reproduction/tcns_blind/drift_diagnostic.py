"""Compare population fits with gain-aligned and constant forcing on separate graphs."""
import numpy as np
from bound_study.design import sequence, power_profile
from bound_study.model import Z, LOW, HIGH, efficient_information
from gain_study.inference import fit_spectra
from record_only.simulation import topology
from validate_reconstruction import LEAK
from .analysis import RESULTS, write_csv
from .experiment import SIZES, FAMILIES, SPANS
from .recordings import window_mode, offsets


def terms(mode):
    n = mode.boundary.shape[1]
    t = mode.transition
    gamma, spectra = [], []
    for driver in mode.drivers:
        p = driver.stationary
        g = p - t @ p @ t.T
        gamma.append(g)
        rows = []
        for mapping, b in zip(driver.maps, mode.boundary):
            u = mapping[:, :n] + 1j*mapping[:, n:2*n]
            end = mapping[:, 2*n:]
            ux = u.T @ end
            rows.append(u.T @ u.conj() - ux @ b.conj().T
                        - b @ ux.conj().T + b @ g @ b.conj().T)
        spectra.append(rows)
    mean = mode.boundary @ (np.eye(len(t)) - t)
    return np.stack(gamma), np.array(spectra), mean


def expected(modes, laws, dwell, cycles, drift):
    width = 9*dwell
    commands, physical, keep = sequence(3*width, dwell, 2)
    power = power_profile("aligned", commands, keep, 3*width, dwell, drift)
    mass = (power - LOW) / (HIGH - LOW)
    a, b = modes[physical[0]].drivers
    state = (1-mass[0])*a.stationary + mass[0]*b.stationary
    means = []
    for cycle in range(3):
        starts = np.zeros((3, *state.shape))
        mixture = np.zeros(3)
        for j in range(cycle*width, (cycle+1)*width):
            r, m = physical[j], mass[j]
            if keep[j]:
                starts[r] += state
                mixture[r] += m
            g0, g1 = laws[r][0]
            t = modes[r].transition
            state = t @ state @ t.T + (1-m)*g0 + m*g1
        k = 3*(dwell-2)
        result = []
        for r, (_, (s0, s1), h) in enumerate(laws):
            m = mixture[r]/k
            result.append((1-m)*s0 + m*s1 + h @ (starts[r]/k) @ h.conj().swapaxes(-1,-2))
        means.append(np.stack(result, axis=1))
    np.testing.assert_allclose(means[1], means[2], atol=2e-14, rtol=1e-13)
    gap = power[keep & (commands == 2)].mean() - power[keep & (commands == 0)].mean()
    return (means[0] + (cycles-1)*means[1])/cycles, gap


def main():
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for n in SIZES:
        base, dwell = offsets(n)
        for family in FAMILIES:
            for seed in range(39010, 39014):
                graph, _ = topology(n, seed, family, 1, .4)
                null = (graph == 0) & ~np.eye(n, dtype=bool)
                for span in SPANS:
                    gains = .90 + span/100 * np.array([-.5,0,.5])
                    cycles = base[-1] * (20//span)**2
                    counts = np.full(3, cycles*3*(dwell-2))
                    modes = [window_mode(graph,g) for g in gains]
                    laws = [terms(m) for m in modes]
                    for drift in (0., .06):
                        spectra, power_gap = expected(modes, laws, dwell, cycles, drift)
                        fit = fit_spectra(spectra, counts, gains, Z, stability_limit=LEAK,
                                          information_fn=efficient_information)
                        absent = fit.weights[null]
                        rows.append(dict(n=n,family=family,graph_id=seed,span=span,rate=drift,
                                    high_minus_low_input_power=power_gap,converged=int(fit.converged),
                                    median_estimated_040=np.median(fit.weights[graph == .4]),
                                    max_abs_null=np.max(abs(absent)),null_rms=np.sqrt(np.mean(absent**2)),
                                    max_abs_null_score=np.max(abs(absent)/fit.standard_errors[null])))
    write_csv("population_drift_diagnostic.csv",rows)
    print(f"Completed {len(rows)} population fits on 24 additional graphs.")


if __name__ == "__main__":
    main()
