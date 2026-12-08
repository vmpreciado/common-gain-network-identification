"""Exact identities and numerical constants used in the first-reader revision."""

from math import ceil, floor, log, sqrt
import sympy as sp


def main():
    t = sp.symbols("t")
    c, leak = sp.Rational(9, 10), sp.Rational(6, 5)
    modes = (sp.Rational(3, 5), sp.S.One)

    def slope(t, w2):
        return 2 * t * (leak - c * t) / ((leak - c * t) ** 2 + w2)

    def curvature(t, w2):
        return t * t / ((leak - c * t) ** 2 + w2)

    assert [slope(t, sp.Rational(99, 100)) for t in modes] == [sp.Rational(5, 9)] * 2
    assert [curvature(t, sp.Rational(99, 100)) for t in modes] == [
        sp.Rational(25, 99),
        sp.Rational(25, 27),
    ]
    assert [slope(t, sp.Rational(1, 4)) for t in modes] == [
        sp.Rational(990, 857),
        sp.Rational(30, 17),
    ]

    # Noncommuting stable graphs provide an exact check of the endpoint identities.
    s = sp.symbols("s")
    I = sp.eye(2)
    G = sp.Matrix([[0, sp.Rational(2, 5)], [-sp.Rational(1, 3), 0]])
    H = sp.Matrix([[0, sp.Rational(-1, 5)], [sp.Rational(1, 4), 0]])
    a, d = sp.Rational(4, 5), sp.S.One

    def matrix(g, gain):
        return (s + leak) * I - gain * g

    ma, md = matrix(G, a), matrix(G, d)
    ta = ma.inv() * md
    tb = matrix(H, a).inv() * matrix(H, d)
    assert (
        ta - tb - (a - d) * (s + leak) * ma.inv() * (G - H) * matrix(H, a).inv()
    ).applyfunc(sp.cancel) == sp.zeros(2)
    u = ta * tb.inv()
    mixed = (s + leak) * ma.inv() * (G - H) * matrix(H, d).inv()
    assert (u - I + (d - a) * mixed).applyfunc(sp.cancel) == sp.zeros(2)
    tr = sp.cancel(sp.trace(u + u.inv() - 2 * I))
    num, den = sp.fraction(tr)
    assert num and sp.degree(num, s) <= sp.degree(den, s) - 2 and sp.degree(den, s) <= 8
    # Characteristic coefficients share one degree-2n denominator, for mixed pencils
    # as well as at a common center. Check this at n=3 on noncommuting rational data.
    gain_g, gain_h = sp.Rational(4, 5), sp.Rational(9, 10)
    g3 = sp.Matrix([[0, 1, -1], [2, 0, 1], [0, 1, 0]]) / 5
    h3 = sp.Matrix([[0, -2, 2], [1, 0, 0], [2, 1, 0]]) / 4
    direction = sp.Matrix([[2, 1, 0], [-1, 0, 2], [1, 2, 1]])
    mg = (s + leak) * sp.eye(3) - gain_g * g3
    mh = (s + leak) * sp.eye(3) - gain_h * h3
    den = sp.expand(mg.det() * mh.det())
    ell = (s + leak) * mg.inv() * direction * mh.inv()
    x = sp.symbols("x")
    coefficients = sp.Poly((mg * mh + x * (s + leak) * direction).det(), x)
    r1 = sp.cancel(coefficients.nth(1) / den)
    r2 = sp.cancel(coefficients.nth(2) / den)
    assert sp.cancel(r1 - sp.trace(ell)) == 0
    # Checking the degree-bounded rational trace identity at 13 exact regular points
    # suffices after clearing the degree-12 denominator.
    for k0 in range(13):
        e0 = ell.subs(s, k0)
        assert (r1**2 - 2 * r2).subs(s, k0) == sp.trace(e0 * e0)
    n1, n2 = coefficients.nth(1), coefficients.nth(2)
    even = sp.Poly(n1 * den.subs(s, -s) + n1.subs(s, -s) * den, s)
    odd = sp.Poly(n2 * den.subs(s, -s) - n2.subs(s, -s) * den, s)
    assert sp.degree(den, s) == 6 and even.degree() <= 10 and odd.degree() <= 9
    assert all(k[0] % 2 == 0 for k, _ in even.terms())
    assert all(k[0] % 2 == 1 for k, _ in odd.terms())

    # Complex precision at an informative frequency.
    p = sp.Matrix([[2, sp.I / 3], [-sp.I / 3, 1]])
    ma, md, ta = [v.subs(s, sp.I / 2) for v in (ma, md, ta)]
    assert (ta.H * (ma.H * p * ma) * ta - md.H * p * md).applyfunc(
        sp.simplify
    ) == sp.zeros(2)

    # At an endpoint, a finite secant equals a linear term minus its quadratic correction.
    z = leak + sp.I / 2
    da = ma.H * p * ma
    dg = md.H * p * md
    kg = G * ma.inv()
    secant = (da - dg) / (d - a)
    assert (secant - da * kg - kg.H * da + (d - a) * kg.H * da * kg).applyfunc(
        sp.simplify
    ) == sp.zeros(2)
    # The three innovation intervals cancel the output and forcing initial states.
    u0, v0 = sp.Rational(3, 5), sp.Rational(9, 10)
    bmat = sp.Matrix([[u0, 1], [0, v0]])
    cmat = sp.Matrix([[1, -2], [1, 4]])
    phi = sp.Matrix([[1, 3], [-1, 2]]) / 6
    w = sp.Matrix([9, 1])
    x = [sp.Matrix([2, -3])]
    xi = [sp.Matrix([k, 3 - k]) for k in (1, 9, -2)]
    eta = [sp.Matrix([k + 1, -k]) for k in (4, -8, 5)]
    for idx in range(3):
        x.append(phi * x[-1] + cmat * w + eta[idx])
        w = bmat * w + xi[idx]
    s0, p0 = u0 + v0, u0 * v0
    e = x[3] - s0 * x[2] + p0 * x[1] - phi * (x[2] - s0 * x[1] + p0 * x[0])
    assert (
        e
        == cmat * ((bmat - s0 * I) * xi[0] + xi[1]) + eta[2] - s0 * eta[1] + p0 * eta[0]
    )

    t = 0.36 / sqrt(8)
    kappa = 0.5 - 2 * (1.05 / (1 - t) ** 2 - 1) / sqrt(8)
    kstar = 0.4 / (sqrt(8) - 0.36)
    dplus = 1.05 * (1 + 0.1 * kstar) ** 2
    cb = 0.4 * kappa / (8 * sqrt(2) * dplus * (5 + kstar))
    r = cb / (1 + cb)
    x = 4 * log(9) + log(60)
    y = 2 * r / (2 * (sqrt(2 + 2 * r) + sqrt(2)))
    k = 1 + floor(x / y**2)
    assert (
        2 * (sqrt(2 * x / k) + x / k) < r <= 2 * (sqrt(2 * x / (k - 1)) + x / (k - 1))
    )
    assert k == 48049448 and 9 * ceil(k / 3) == 144148347
    print(
        "Verified two-endpoint identities, the characteristic-coefficient degree bounds, the two-root residual, and the worked duration."
    )


if __name__ == "__main__":
    main()
