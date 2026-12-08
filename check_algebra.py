"""Numerical checks of the three-gain inverse and the ideal one-edge information formula."""

import numpy as np


def recover_population(gains, spectra, z):
    """Return G and Q from three exact population spectra in target-row, source-column order."""
    gains = np.asarray(gains, dtype=float)
    spectra = np.asarray(spectra, dtype=complex)
    if gains.shape != (3,) or np.unique(gains).size != 3 or z.real * z.imag == 0:
        raise ValueError(
            "Use three distinct gains and a nodal inverse with nonzero real and imaginary parts"
        )
    if spectra.ndim != 3 or spectra.shape[0] != 3 or spectra.shape[1] != spectra.shape[2]:
        raise ValueError("Expected three square spectral matrices")
    n = spectra.shape[-1]
    # Flatten only the matrix entries. Interpolate each entry over the same three gains.
    coefficients = np.linalg.solve(
        np.vander(gains, 3, increasing=True), np.linalg.inv(spectra).reshape(3, -1)
    )
    p = coefficients[0].reshape(n, n) / abs(z) ** 2
    p = (p + p.conj().T) / 2
    np.linalg.cholesky(p)
    # The linear coefficient is a real-linear function of the real entries of G.
    linear = -coefficients[1]
    columns = []
    for basis in np.eye(n * n).reshape(n * n, n, n):
        value = np.conj(z) * p @ basis + z * basis.T @ p
        columns.append(np.r_[value.real.ravel(), value.imag.ravel()])
    operator = np.column_stack(columns)
    graph, _, rank, _ = np.linalg.lstsq(operator, np.r_[linear.real, linear.imag], rcond=None)
    if rank != n * n:
        raise ArithmeticError("The coefficient system is numerically rank deficient")
    return graph.reshape(n, n), np.linalg.inv(p)


def main():
    rng = np.random.default_rng(306231)
    levels = np.array([0.8, 0.9, 1.0])
    for n in (3, 5):
        graph = rng.normal(0, 0.12, (n, n))
        np.fill_diagonal(graph, 0.0)
        v = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        q = np.eye(n) + v @ v.conj().T / n
        for omega in (0.42, 1.7):
            z = 1.2 + 1j * omega
            transfer = np.linalg.inv(z * np.eye(n) - levels[:, None, None] * graph)
            spectra = transfer @ q @ transfer.conj().swapaxes(-1, -2)
            ghat, qhat = recover_population(levels, spectra, z)
            np.testing.assert_allclose(ghat, graph, atol=3e-11)
            np.testing.assert_allclose(qhat, q, atol=3e-11)
    edge = 0.4
    g = np.array([[0.0, edge], [0.0, 0.0]])
    for span in (0.2, 0.1, 0.05):
        frequencies = (0.3, 0.8, 1.4)
        total = 0.0
        for w in frequencies:
            z = 1.2 + 1j * w
            center = z * np.eye(2) - 0.9 * g
            for a in 0.9 + span * np.array([-0.5, 0, 0.5]):
                u = np.linalg.solve(z * np.eye(2) - a * g, center)
                s = u @ u.conj().T
                total += np.trace(s).real - 2 - np.linalg.slogdet(s)[1]
        theory = edge**2 * span**2 / 2 * sum(1 / abs(1.2 + 1j * w) ** 2 for w in frequencies)
        np.testing.assert_allclose(total, theory, atol=3e-15)
    print(
        "Recovered the signed graphs and full complex input spectra. Verified the ideal multiband KL formula."
    )


if __name__ == "__main__":
    main()
