"""Verify the two-positive-gain ambiguity at one frequency using exact rational matrices."""

import sympy as sp


def twin_graph(group_weights):
    """Four twin pairs. The three weights correspond to XOR shifts 1, 2 and 3."""
    graph = sp.zeros(8)
    for group in range(4):
        first = 2 * group
        graph[first, first + 1] = graph[first + 1, first] = sp.Rational(17, 20)
        for shift, weight in enumerate(group_weights, start=1):
            other = 2 * (group ^ shift)
            graph[first : first + 2, other : other + 2] = sp.ones(2) * weight / 2
    return graph


def check():
    low, middle, high = sp.Rational(4, 5), sp.Rational(9, 10), sp.Integer(1)
    leak, frequency_squared = sp.Rational(6, 5), sp.Rational(24, 25)
    identity = sp.eye(8)
    scale = sp.diag(4, 4, 1, 1, 1, 1, 1, 1)
    edge, bridge = sp.Rational(1, 5), sp.Rational(1, 20)
    graphs = [twin_graph((0, edge, bridge)), twin_graph((edge, 0, bridge))]

    def energy(graph, gain):
        # This real matrix equals (zI - gain*G)(zI - gain*G)* for symmetric G.
        return (leak * identity - gain * graph) ** 2 + frequency_squared * identity

    def spectrum(graph, gain):
        # The input spectrum equals energy(graph, low) in the symmetric coordinates.
        # These matrix polynomials commute. The diagonal scaling changes units in both worlds.
        return scale * energy(graph, gain).inv() * energy(graph, low) * scale

    assert [(scale * g * scale.inv())[0, 2] for g in graphs] == [0, sp.Rational(2, 5)]
    assert all(max(map(abs, g.eigenvals())) == sp.Rational(11, 10) for g in graphs)
    assert all(energy(g, low).is_positive_definite for g in graphs)
    gaps = [
        max(map(abs, spectrum(graphs[1], v) - spectrum(graphs[0], v)))
        for v in (low, middle, high)
    ]
    assert gaps == [0, sp.Rational(128, 17445), 0]
    return gaps


if __name__ == "__main__":
    print("Maximum entrywise spectral differences at gains 0.80, 0.90, 1.00:", check())
