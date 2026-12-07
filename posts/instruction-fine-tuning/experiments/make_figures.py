"""Draw the pilot's data figures from the recorded results (white background, blog palette).

    python make_figures.py --run Qwen2.5-1.5B_seed0 --probe Qwen2.5-1.5B
writes ../figures/fig-pilot-loss.png and ../figures/fig-pilot-memory.png
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pilot_common import HERE, RESULTS

INK, MUTED, GRID = "#24221f", "#6b665e", "#e6e2da"
BLUE, ORANGE = "#2a56a0", "#c2672b"  # checked with the dataviz palette validator (CVD and contrast)
FIGURES = HERE.parent / "figures"

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="Qwen2.5-1.5B_seed0")
parser.add_argument("--probe", default="Qwen2.5-1.5B")
args = parser.parse_args()

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
})


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# ---- loss curve
summary = json.loads((RESULTS / f"train_summary_{args.run}.json").read_text(encoding="utf-8"))
log = [json.loads(l) for l in open(RESULTS / f"train_log_{args.run}.jsonl", encoding="utf-8")]
steps = [r["step"] + 1 for r in log]
fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
style(ax)
ax.plot(steps, [r["loss"] for r in log], color=BLUE, linewidth=1.2, alpha=0.85,
        label="Training loss of each step (32 different conversations)")
val_x = [0] + [r["step"] + 1 for r in log if "val_loss" in r]
val_y = [summary["val_loss_before"]] + [r["val_loss"] for r in log if "val_loss" in r]
ax.plot(val_x, val_y, color=ORANGE, linewidth=2, linestyle="--", marker="o", markersize=6,
        markeredgecolor="white", markeredgewidth=1.5, label=f"Validation loss ({summary['val_conversations']} conversations)")
ax.annotate(f"{val_y[0]:.3f}", (val_x[0], val_y[0]), textcoords="offset points", xytext=(-6, 0),
            ha="right", va="center", color=INK, fontsize=10)
ax.annotate(f"{val_y[-1]:.3f}", (val_x[-1], val_y[-1]), textcoords="offset points", xytext=(6, 0),
            ha="left", va="center", color=INK, fontsize=10)
ax.set_xlabel("Optimizer step (effective batch of 32 conversations)")
ax.set_ylabel("Loss per supervised token (nats)")
ax.set_xlim(-12, steps[-1] + 13)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=9.5)
fig.tight_layout()
fig.savefig(FIGURES / "fig-pilot-loss.png")
plt.close(fig)

# ---- peak memory against sequence length
probe = json.loads((RESULTS / f"memory_probe_{args.probe}.json").read_text(encoding="utf-8"))
rows = [r for r in probe["rows"] if "peak_allocated_bytes" in r]
gib = 2**30
fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
style(ax)
x = [r["length"] for r in rows]
series = [("peak_allocated_bytes", BLUE, "-", "Allocated by tensors (torch.cuda.max_memory_allocated)", (0, -17)),
          ("peak_reserved_bytes", ORANGE, "--", "Reserved by PyTorch's caching allocator", (0, 9))]
for key, color, style_, label, offset in series:
    y = [r[key] / gib for r in rows]
    ax.plot(x, y, color=color, linewidth=2, linestyle=style_, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=1.5, label=label)
    for xi, yi in zip(x, y):
        ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=offset, ha="center",
                    fontsize=9, color=INK)
card = probe["gpu_total_memory_bytes"] / gib
ax.axhline(card, color=MUTED, linewidth=1, linestyle=":")
ax.text(x[0] - 60, card, f"dedicated memory of the GPU, {card:.1f} GiB", va="bottom", fontsize=9, color=MUTED)
state = probe["model_state_allocated_bytes"] / gib
ax.axhline(state, color=MUTED, linewidth=1, linestyle=":")
ax.text(x[-1] + 60, state, f"weights and adapters, {state:.2f} GiB", va="top", ha="right", fontsize=9, color=MUTED)
ax.set_ylim(2, max(r["peak_reserved_bytes"] for r in rows) / gib * 1.1)
ax.set_xlim(x[0] - 120, x[-1] + 120)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=9.5)
ax.set_xticks(x)
ax.set_xlabel("Conversation length (tokens), microbatch of one")
ax.set_ylabel("Peak GPU memory of one step (GiB)")
fig.tight_layout()
fig.savefig(FIGURES / "fig-pilot-memory.png")
plt.close(fig)
print("wrote", FIGURES / "fig-pilot-loss.png", FIGURES / "fig-pilot-memory.png")
