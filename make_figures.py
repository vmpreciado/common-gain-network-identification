"""Regenerate the two mechanism figures from the stated models and archived estimates."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evidence"
OUT = ROOT / "figures"
BLUE, PLUM = "#17688B", "#7D5084"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.3,
        "axes.titlesize": 8.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def load_table(name):
    with (DATA / name).open() as source:
        return list(csv.DictReader(source))


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#77848C")
    ax.tick_params(width=0.6, length=3)
    ax.grid(axis="y", color="#D7DFE3", lw=0.5)
    ax.set_axisbelow(True)


def theory():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.05, 2.54))
    fig.subplots_adjust(left=0.10, right=0.986, bottom=0.19, top=0.69, wspace=0.44)
    for a in (ax, bx):
        clean(a)
    gains = np.linspace(0.8, 1.0, 160)
    for ref, omega2, color, ls, label in (
        (0.8, 0.96, BLUE, "-", "Equal endpoint powers"),
        (0.9, 0.99, PLUM, "--", "Equal center power and slope"),
    ):

        def ratio(t, a):
            return ((1.2 - ref * t) ** 2 + omega2) / ((1.2 - a * t) ** 2 + omega2)

        ax.plot(
            gains,
            1e3 * (ratio(1.0, gains) - ratio(0.6, gains)),
            color=color,
            ls=ls,
            lw=1.65,
            label=label,
        )
    ax.axhline(0, color="#687880", lw=0.65, zorder=1)
    ax.plot([0.8, 1.0], [0, 0], "o", color=BLUE, ms=4, mfc="white")
    ax.plot(0.9, 0, "s", color=PLUM, ms=4, mfc="white")
    ax.set(
        xlabel="Common coupling gain",
        ylabel=r"Modal power difference ($\times 10^{-3}$)",
        xticks=[0.80, 0.85, 0.90, 0.95, 1.0],
    )
    ax.set_title("(a)  Spectral ambiguity", loc="left", weight="bold", y=1.34)
    ax.legend(
        loc="lower left",
        frameon=False,
        bbox_to_anchor=(-0.015, 1.005),
        handlelength=1.7,
        labelspacing=0.18,
        borderaxespad=0,
    )
    rows = sorted(load_table("single_bin.csv"), key=lambda r: float(r["span"]))
    span = np.array([float(r["span"]) for r in rows])
    kl = np.array([float(r["kl_per_vector"]) for r in rows])
    more = []
    for width in span:
        levels = 0.9 + width * np.array([-0.5, 0, 0.5])

        def modal_power(t):
            return ((1.2 - 0.9 * t) ** 2 + 0.5**2) / ((1.2 - levels * t) ** 2 + 0.5**2)

        log_ratio = np.log(modal_power(1.0) / modal_power(0.6))
        more.append(np.mean(4 * np.sinh(log_ratio / 2.0) ** 2))
    both = (kl + np.asarray(more)) / 2
    bx.loglog(
        100 * span,
        both / both[-1],
        marker="o",
        ms=4,
        mfc="white",
        lw=1.6,
        color=BLUE,
        label="Two frequencies",
    )
    bx.loglog(
        100 * span,
        kl / kl[-1],
        marker="s",
        ms=4,
        mfc="white",
        lw=1.6,
        color=PLUM,
        ls="--",
        label="One frequency",
    )
    bx.set_xticks([2.5, 5, 10, 20], ["2.5", "5", "10", "20"])
    bx.set_yticks([0.0001, 0.001, 0.01, 0.1, 1.0])
    bx.minorticks_off()
    bx.set(
        xlabel="Gain span (%)", ylabel="Relative KL divergence", ylim=(0.00009, 1.45)
    )
    bx.set_title("(b)  Information per observation", loc="left", weight="bold", y=1.34)
    bx.legend(
        loc="lower left",
        frameon=False,
        bbox_to_anchor=(-0.015, 1.005),
        handlelength=1.7,
        labelspacing=0.18,
        borderaxespad=0,
    )
    fig.savefig(
        OUT / "gain_information.pdf",
        metadata={"Title": "Gain contrast and single-frequency information"},
    )
    plt.close(fig)


def drift():
    rows = load_table("schedule_control.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.25), sharey=True)
    fig.subplots_adjust(left=0.078, right=0.995, bottom=0.23, top=0.76, wspace=0.15)
    styles = (
        ("fixed", PLUM, "s", "-", "Fixed aligned drift"),
        ("scaled", "#BA672E", "D", "--", "Drift scaled with span"),
        ("constant", BLUE, "o", "-", "Constant power"),
        ("cycle_relabel", "#20846A", "x", ":", "Gain order rotated"),
    )
    for ax, n in zip(axes, (12, 20, 32)):
        clean(ax)
        for name, color, marker, ls, label in styles:
            cells = [
                [
                    float(r["edge_max"])
                    for r in rows
                    if int(r["n"]) == n
                    and int(r["span"]) == v
                    and r["scenario"] == name
                ]
                for v in (20, 10, 5)
            ]
            assert all(len(cell) == 8 for cell in cells)
            ax.plot(
                range(3),
                np.median(cells, axis=1),
                marker=marker,
                ms=4.3,
                mfc="white",
                color=color,
                ls=ls,
                lw=1.4,
                label=label,
            )
        ax.set(
            xticks=range(3),
            xticklabels=["20", "10", "5"],
            xlabel="Gain span (%)",
            xlim=(-0.14, 2.14),
            ylim=(-0.005, 0.191),
        )
        ax.set_title(f"{n} nodes", fontsize=8.5, pad=3)
    axes[0].set_ylabel("Largest spurious weight")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        handlelength=1.8,
        columnspacing=1.15,
        frameon=False,
        bbox_to_anchor=(0.52, 1.005),
    )
    fig.savefig(
        OUT / "drift_control.pdf",
        metadata={"Title": "Effects of forcing and switching order"},
    )
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    theory()
    drift()
