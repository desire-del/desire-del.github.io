"""Draw the data figure of the Hi!ckathon project page from the recorded v7 reports.

Inputs: results/v7_polit_training.json and results/v7_polit_training_ga_ext.json, copied unchanged
from reports/ in https://github.com/desire-del/hparis (aggregate metrics only, no speech text).

    python experiments/make_figures.py     # writes figures/fig-weight-selection.png
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
INK, MUTED, ACCENT, GRID = "#24221f", "#6b665e", "#2a56a0", "#e4e1da"


def load_grid(names, key):
    """Union of the grids recorded in several reports, one row per weight."""
    rows = {}
    for name in names:
        for r in json.loads((HERE / "results" / name).read_text())[key]:
            rows.setdefault(r["grid_weight"], r)
    return [rows[w] for w in sorted(rows)]


def panel_pair(ax_top, ax_bottom, rows, chosen, title, xlabel):
    w = [r["grid_weight"] for r in rows]
    x = list(range(len(w)))
    mean = [r["fold_spearman_mean"] for r in rows]
    sd = [r["fold_spearman_std"] for r in rows]
    eb = [r["emobank_test"]["pearson"] for r in rows]
    budget = rows[0]["emobank_test_base_pearson"] - 0.01
    ok = [e >= budget for e in eb]

    ax_top.errorbar(x, mean, yerr=sd, color=ACCENT, lw=2, marker="o", ms=7, capsize=3, elinewidth=1)
    ax_top.set_title(title, loc="left", color=INK, fontsize=12)
    ax_top.set_ylabel("Spearman, mean of\n5 speaker folds", color=INK)

    ax_bottom.plot(x, eb, color=MUTED, lw=2)
    for xi, e, good in zip(x, eb, ok):
        ax_bottom.plot(xi, e, marker="o", ms=7, color=MUTED, mfc=MUTED if good else "white", mew=1.5)
    ax_bottom.axhline(budget, color=INK, lw=1, ls="--")
    ax_bottom.annotate("budget: base − 0.01", (x[0], budget), xytext=(0, -4), textcoords="offset points",
                       ha="left", va="top", color=INK, fontsize=9)
    ax_bottom.set_ylabel("EmoBank test\nPearson", color=INK)
    ax_bottom.set_xlabel(xlabel, color=INK)
    ax_bottom.set_xticks(x, [f"{v:g}" for v in w])

    ci = w.index(chosen)
    for ax in (ax_top, ax_bottom):
        ax.axvspan(ci - 0.35, ci + 0.35, color=ACCENT, alpha=0.08, lw=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED)
    ax_top.annotate(f"chosen: {chosen:g}", (ci, 0.03), xycoords=("data", "axes fraction"),
                    ha="center", va="bottom", color=ACCENT, fontsize=9)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharex="col", gridspec_kw={"height_ratios": [1.3, 1]})
    panel_pair(axes[0, 0], axes[1, 0], load_grid(["v7_polit_training.json"], "grid_V"), 0.3,
               "Valence: weight of the Cochrane sentences", "sample weight of Cochrane (valence)")
    ga = load_grid(["v7_polit_training.json", "v7_polit_training_ga_ext.json"], "grid_gennaro_ash")
    panel_pair(axes[0, 1], axes[1, 1], ga, 2.0,
               "Arousal: weight of Gennaro & Ash", "sample weight of Gennaro & Ash\n(Cochrane arousal weight fixed at 0.05)")
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "fig-weight-selection.png", dpi=200, facecolor="white")
    print("wrote", OUT / "fig-weight-selection.png")


if __name__ == "__main__":
    main()
