"""Figures for the open-house poster (no pictures of people: diagrams and density / flow maps only)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend-m8-convlstm"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(ROOT / "backend-m8-convlstm" / "scripts"))
from cross_test import med_videos  # noqa: E402

OUT = ROOT / "report" / "poster_assets"
NAVY, BLUE, GREY = "#14213d", "#1d4ed8", "#5b6573"
plt.rcParams["font.family"] = "Calibri" if any("Calibri" in f.name for f in matplotlib.font_manager.fontManager.ttflist) else "DejaVu Sans"


def pipeline():
    steps = [("Recorded\nvideo", "upload, check,\nsample 5 fps"), ("Person\ndetection", "YOLOv8n,\nper frame"),
             ("Density", "fixed 32×18\ngrid"), ("Movement", "optical flow\n(Farnebäck)"),
             ("Behaviour\nrules", "4 rule\nindicators"), ("ConvLSTM", "learns from\n8-step windows"),
             ("Risk level\nand alerts", "Safe, Warning,\nDangerous: now\nand +1, +3, +5 s")]
    fig, ax = plt.subplots(figsize=(13, 2.7)); ax.axis("off"); ax.set_xlim(0, 13); ax.set_ylim(0, 2.7)
    w, gap = 1.62, 0.26
    for k, (title, sub) in enumerate(steps):
        x = 0.05 + k * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 1.35), w, 1.2, boxstyle="round,pad=0.02,rounding_size=0.08", fc=BLUE if k == 5 else NAVY, ec="none"))
        ax.text(x + w / 2, 1.95, title, ha="center", va="center", color="white", fontsize=14, fontweight="bold")
        ax.text(x + w / 2, 0.72, sub, ha="center", va="center", color=GREY, fontsize=12)
        if k < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.02, 1.95), xytext=(x + w + 0.02, 1.95), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6))
    fig.savefig(OUT / "fig1_pipeline.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)


def normal_vs_panic():
    videos = med_videos()
    for v in videos:
        panic, calm = np.where(v.y == 2)[0], np.where(v.y == 0)[0]
        if len(panic) > 40 and len(calm) > 40:
            break
    a, b = calm[len(calm) // 2], panic[len(panic) // 2]
    speed = lambda s: np.hypot(v.x[s, 1], v.x[s, 2])
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.3))
    dmax = max(v.x[a, 0].max(), v.x[b, 0].max()); fmax = max(speed(a).max(), speed(b).max())
    for col, (s, name) in enumerate(((a, "Normal movement"), (b, "Panic"))):
        axes[0, col].imshow(v.x[s, 0], cmap="viridis", vmin=0, vmax=dmax); axes[0, col].set_title(name, fontsize=13, fontweight="bold")
        axes[1, col].imshow(speed(s), cmap="magma", vmin=0, vmax=fmax)
    axes[0, 0].set_ylabel("Density", fontsize=12); axes[1, 0].set_ylabel("Movement speed", fontsize=12)
    for ax in axes.ravel(): ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(OUT / "fig2_normal_vs_panic.png", dpi=200, facecolor="white"); plt.close(fig)
    print("video", v.number, "calm step", a, "panic step", b, "mean speed calm/panic", float(speed(a).mean()), float(speed(b).mean()))


if __name__ == "__main__":
    pipeline(); normal_vs_panic()
