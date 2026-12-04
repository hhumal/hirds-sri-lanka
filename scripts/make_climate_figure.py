"""Figure 9: climate-change factors by duration and by return period."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "data", "04_derived", "climate_factors.csv")
FIG = os.path.join(ROOT, "manuscript", "figures")
SUB = os.path.join(ROOT, "submission")

COMBOS = [
    ("ssp245", "2041-2060", "SSP2-4.5, 2041–2060", "#e3a06b"),
    ("ssp245", "2081-2100", "SSP2-4.5, 2081–2100", "#b4472a"),
    ("ssp585", "2041-2060", "SSP5-8.5, 2041–2060", "#7d9ab3"),
    ("ssp585", "2081-2100", "SSP5-8.5, 2081–2100", "#2f4f6f"),
]

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 9, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
})


def panel(ax, x, mid, lo, hi, color, label):
    ax.plot(x, mid, color=color, lw=1.3, marker="o", ms=3, label=label)
    ax.fill_between(x, lo, hi, color=color, alpha=0.14, lw=0)


def main():
    d = pd.read_csv(CSV)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), dpi=330)

    ax = axes[0]
    for scen, epoch, label, color in COMBOS:
        x = d[(d.scenario == scen) & (d.epoch == epoch) &
              (d.return_period == 100)].sort_values("duration_h")
        panel(ax, x.duration_h, x.factor, x.lower, x.upper, color, label)
    ax.set_xscale("log")
    ax.set_xticks([24, 48, 72, 96, 120])
    ax.set_xticklabels(["24", "48", "72", "96", "120"])
    ax.minorticks_off()
    ax.set_xlabel("duration (h)")
    ax.set_ylabel("100-year factor")
    ax.set_ylim(0.95, 1.9)
    ax.axhline(1, color="0.4", lw=0.6, ls="--")
    ax.grid(alpha=0.25, lw=0.4)
    ax.text(0.02, 0.96, "(a)", transform=ax.transAxes, va="top", fontweight="bold")

    ax = axes[1]
    for scen, epoch, label, color in COMBOS:
        x = d[(d.scenario == scen) & (d.epoch == epoch) &
              (d.duration_h == 24)].sort_values("return_period")
        panel(ax, x.return_period, x.factor, x.lower, x.upper, color, label)
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 20, 50, 100, 250])
    ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "250"])
    ax.minorticks_off()
    ax.set_xlabel("return period (years)")
    ax.set_ylabel("24-hour factor")
    ax.set_ylim(0.95, 1.9)
    ax.axhline(1, color="0.4", lw=0.6, ls="--")
    ax.grid(alpha=0.25, lw=0.4)
    ax.text(0.02, 0.96, "(b)", transform=ax.transAxes, va="top", fontweight="bold")

    fig.tight_layout(rect=(0, 0.07, 1, 1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    os.makedirs(FIG, exist_ok=True)
    out = os.path.join(FIG, "figure_climate.png")
    fig.savefig(out)
    plt.close(fig)

    for path in [os.path.join(SUB, "02_figures", "Figure_9.png"),
                 os.path.join(SUB, "01_manuscript", "figures", "figure_climate.png")]:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(out, "rb") as src, open(path, "wb") as dst:
            dst.write(src.read())
    print("wrote", out, os.path.getsize(out), "bytes")


if __name__ == "__main__":
    main()
