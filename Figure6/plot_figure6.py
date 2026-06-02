#!/usr/bin/env python3
"""Figure 6 (paper style): measured energy (bars, left axis) + per-step latency
   (markers, right axis), GPT-2 S/M/L, B in {1,4,16}, T in {64..1024}.
   Baseline=blue, Offloading=gray hatched, LayUp=dark red. Markers: o / s / ^.
   Per-panel y-axis: energy bars fill ~75% of the panel and latency markers
   float in the upper region above the bars (as in the paper). Missing (OOM)
   configs get a pink shaded column + 'OOM'.
Data: figure6_data.csv   Usage: python3 plot_figure6.py
"""
import os, math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "figure6_data.csv"))
df["latency_ms"] = pd.to_numeric(df["latency_ms"], errors="coerce")

BATCHES = [1, 4, 16]
MODELS = [("small", "Small"), ("medium", "Medium"), ("large", "Large")]
SEQS = [64, 128, 256, 512, 1024]
METHODS = ["Baseline", "Offloading", "LayUp"]
BAR_C = {"Baseline": "#4C72B0", "Offloading": "#8C8C8C", "LayUp": "#B5454A"}
HATCH = {"Baseline": "", "Offloading": "//", "LayUp": ""}
MK = {"Baseline": "o", "Offloading": "s", "LayUp": "^"}

def nice_ceil(v):
    if v <= 0:
        return 1.0
    exp = math.floor(math.log10(v)); f = v / 10 ** exp
    nf = 1 if f <= 1 else 2 if f <= 2 else 2.5 if f <= 2.5 else 5 if f <= 5 else 10
    return nf * 10 ** exp

fig, axes = plt.subplots(len(BATCHES), len(MODELS), figsize=(15, 9))
width = 0.27
for r, B in enumerate(BATCHES):
    for c, (mkey, mlabel) in enumerate(MODELS):
        ax = axes[r][c]; ax2 = ax.twinx()
        x = np.arange(len(SEQS))
        panel = df[(df.batch == B) & (df.model == mkey)]
        emax = panel["energy_J"].max() if not panel.empty else 1.0
        lmax = panel["latency_ms"].max() / 1000.0 if panel["latency_ms"].notna().any() else 1.0
        # energy bars fill ~72% of panel; latency markers occupy upper region
        e_top = nice_ceil(emax / 0.72)
        l_top = lmax / 0.82 if lmax > 0 else 1.0
        ax.set_ylim(0, e_top); ax2.set_ylim(0, l_top)
        for j, method in enumerate(METHODS):
            sub = panel[panel.method == method]
            for k, T in enumerate(SEQS):
                row = sub[sub.seq_len == T]
                xb = x[k] + (j - 1) * width
                if row.empty:
                    continue
                ax.bar(xb, row.energy_J.iloc[0], width, color=BAR_C[method],
                       hatch=HATCH[method], edgecolor="black", linewidth=0.4, zorder=3)
                lat = row.latency_ms.iloc[0]
                if not pd.isna(lat):
                    ax2.plot(xb, lat / 1000.0, MK[method], color=BAR_C[method],
                             markersize=5.5, markeredgecolor="black", markeredgewidth=0.3, zorder=4)
        # OOM columns
        for k, T in enumerate(SEQS):
            if panel[panel.seq_len == T].empty:
                ax.axvspan(x[k] - 0.5, x[k] + 0.5, color="#ffd9d9", alpha=0.6, zorder=0)
                ax.text(x[k], e_top * 0.5, "OOM", color="red", ha="center", va="center",
                        fontsize=9, fontweight="bold", rotation=0)
        ax.set_xticks(x); ax.set_xticklabels(SEQS, fontsize=9)
        ax.set_xlim(-0.6, len(SEQS) - 0.4)
        ax.text(0.04, 0.92, f"{mlabel} (B={B})", transform=ax.transAxes, fontsize=11,
                fontweight="bold", va="top", bbox=dict(fc="white", ec="0.5", boxstyle="round,pad=0.25"))
        if c == 0: ax.set_ylabel("Energy (J)", fontsize=10)
        if c == len(MODELS) - 1: ax2.set_ylabel("Latency (s)", fontsize=10)
        if r == len(BATCHES) - 1: ax.set_xlabel("Sequence Length", fontsize=10)
        ax.set_axisbelow(True); ax.grid(axis="y", alpha=0.2)

legend = [Patch(fc=BAR_C["Baseline"], ec="k", label="Baseline"),
          Patch(fc=BAR_C["Offloading"], ec="k", hatch="//", label="Offloading"),
          Patch(fc=BAR_C["LayUp"], ec="k", label="LayUp"),
          Patch(fc="white", ec="k", label="= Energy (left)"),
          Line2D([], [], marker="o", color="k", linestyle="none", label="= Latency (right)")]
fig.legend(handles=legend, loc="upper center", ncol=5, fontsize=11, bbox_to_anchor=(0.5, 1.0))
plt.tight_layout(rect=[0, 0, 1, 0.97])
out = os.path.join(HERE, "figure6.png")
plt.savefig(out, dpi=125, bbox_inches="tight")
print("saved", out)
