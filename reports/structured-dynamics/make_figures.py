"""Render the four evidence figures from the committed terminal-log measurements."""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).parent
DATA = json.loads((ROOT / "results.json").read_text())
OUT = ROOT / "images"
OUT.mkdir(exist_ok=True)

INK = "#17202A"
BLUE = "#276FBF"
TEAL = "#18A999"
ORANGE = "#F28E2B"
RED = "#D1495B"
GRAY = "#8A94A6"
LIGHT = "#E9EEF5"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#CAD2DD",
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


probe = DATA["probe_nmse"]
methods = ["frozen_cls", "frozen_average", "single_token", "primary_only", "structured_task_token"]
labels = ["Frozen CLS", "Frozen avg.", "Single token", "Primary only", "SDM task token"]
colors = [GRAY, "#A7AFBD", ORANGE, TEAL, BLUE]
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.25), sharey=False)
for ax, task, title in zip(axes, ["camera", "object"], ["Camera motion", "Object motion"]):
    series = []
    for method in methods:
        if method == "structured_task_token":
            token = "structured_primary" if task == "camera" else "structured_residual"
            series.append(np.array(probe[token][task]))
        else:
            series.append(np.array(probe[method][task]))
    means = np.array([values.mean() for values in series])
    stds = np.array([values.std(ddof=1) for values in series])
    bars = ax.bar(np.arange(len(methods)), means, yerr=stds, capsize=3,
                  color=colors, edgecolor="white", linewidth=0.8)
    ax.set_xticks(np.arange(len(methods)), labels, rotation=22, ha="right")
    ax.set_ylabel("Held-out normalized MSE ↓")
    ax.set_title(title)
    ax.grid(axis="y", color=LIGHT, linewidth=0.9)
    ax.set_axisbelow(True)
    ax.set_ylim(0.72, 1.31)
    for bar, value in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.025, f"{value:.3f}",
                ha="center", va="bottom", fontsize=8.7, fontweight="bold")
fig.suptitle("Structured tokens beat frozen descriptors but do not dominate learned controls",
             fontsize=13, fontweight="bold", y=1.03)
finish(fig, "headline_probes.png")


fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
seeds = np.array(DATA["seeds"])
for ax, task, title in zip(axes, ["camera", "object"], ["Camera probe", "Object probe"]):
    p = np.array(probe["structured_primary"][task])
    r = np.array(probe["structured_residual"][task])
    for i in range(len(seeds)):
        ax.plot([0, 1], [p[i], r[i]], color=LIGHT, linewidth=2.2, zorder=1)
    ax.scatter(np.zeros_like(seeds), p, s=52, color=BLUE, label="Primary token", zorder=2)
    ax.scatter(np.ones_like(seeds), r, s=52, color=RED, label="Residual token", zorder=2)
    ax.set_xticks([0, 1], ["Primary", "Residual"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylabel("Normalized MSE ↓")
    ax.set_title(title)
    ax.grid(axis="y", color=LIGHT)
    ax.text(0.5, min(p.min(), r.min()) - 0.004,
            f"mean p−r = {np.mean(p-r):+.3f}", ha="center", va="top", fontsize=9)
axes[0].legend(frameon=False, loc="upper left")
fig.suptitle("Primary leans toward camera motion; object specialization is unresolved",
             fontsize=13, fontweight="bold", y=1.03)
finish(fig, "token_specialization.png")


fig, ax = plt.subplots(figsize=(7.6, 4.35))
structured = np.array(DATA["mixed_prediction_nmse"]["structured"])
primary = np.array(DATA["mixed_prediction_nmse"]["primary_only"])
for i, seed in enumerate(seeds):
    ax.plot([0, 1], [primary[i], structured[i]], color=LIGHT, linewidth=2.6, zorder=1)
    ax.text(1.06, structured[i], f"seed {seed}", va="center", fontsize=8.5, color=GRAY)
ax.scatter(np.zeros_like(seeds), primary, s=64, color=TEAL, label="Primary only", zorder=2)
ax.scatter(np.ones_like(seeds), structured, s=64, color=BLUE, label="Primary + residual", zorder=2)
ax.set_xticks([0, 1], ["Primary only", "Primary + residual"])
ax.set_xlim(-0.4, 1.45)
ax.set_ylabel("Combined-motion feature-prediction NMSE ↓")
ax.set_title("Adding the residual stage worsened prediction in all four seeds")
ax.grid(axis="y", color=LIGHT)
ax.legend(frameon=False, loc="upper left")
ax.text(0.5, 1.165, f"mean change = {np.mean(structured-primary):+.3f}",
        ha="center", fontweight="bold", color=RED)
finish(fig, "mixed_prediction.png")


sweep = DATA["anchor_sweep"]
lam = np.array(sweep["lambda"])
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.15))
axes[0].plot(lam, sweep["primary_camera"], marker="o", color=BLUE, label="Primary · camera")
axes[0].plot(lam, sweep["residual_camera"], marker="o", color=RED, label="Residual · camera")
axes[0].plot(lam, sweep["primary_object"], marker="s", color=TEAL, label="Primary · object")
axes[0].plot(lam, sweep["residual_object"], marker="s", color=ORANGE, label="Residual · object")
axes[0].set_title("Probe specialization")
axes[0].set_ylabel("Normalized MSE ↓")
axes[0].set_xlabel("Static-camera anchor weight")
axes[0].grid(color=LIGHT)
axes[0].legend(frameon=False, fontsize=8.4)
axes[1].plot(lam, sweep["structured_prediction"], marker="o", color=BLUE,
             label="Primary + residual")
axes[1].plot(lam, sweep["primary_only_prediction"], linestyle="--", color=TEAL,
             label="Primary only")
axes[1].set_title("Combined-motion prediction")
axes[1].set_ylabel("Normalized MSE ↓")
axes[1].set_xlabel("Static-camera anchor weight")
axes[1].grid(color=LIGHT)
axes[1].legend(frameon=False)
fig.suptitle("A stronger weak anchor sharpens camera separation but does not reverse the negative ablation",
             fontsize=12.5, fontweight="bold", y=1.03)
finish(fig, "anchor_sweep.png")


for task in ("camera", "object"):
    task_summary = {
        method: round(float(values.mean()), 4)
        for method, values in zip(methods, [
            np.array(probe["frozen_cls"][task]),
            np.array(probe["frozen_average"][task]),
            np.array(probe["single_token"][task]),
            np.array(probe["primary_only"][task]),
            np.array(probe["structured_primary" if task == "camera" else "structured_residual"][task]),
        ])
    }
    print(task, task_summary)
print("primary_minus_residual_camera", round(float(np.mean(
    np.array(probe["structured_primary"]["camera"]) -
    np.array(probe["structured_residual"]["camera"]))), 4))
print("primary_minus_residual_object", round(float(np.mean(
    np.array(probe["structured_primary"]["object"]) -
    np.array(probe["structured_residual"]["object"]))), 4))
print("mixed_prediction_delta", round(float(np.mean(structured-primary)), 4))
