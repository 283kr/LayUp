#!/usr/bin/env python3
"""Figure 5 (paper style): per-step latency (stacked FWD/Zerograd/BWD/GradNorm/
   P_update) + memory usage (red dots, right axis), GPT-2 across LayUp configs
   (B=1, T=512). x grouped by config; within each group, adjacent S/M/L bars.
   LayUp configs show BWD & P_update parallelized as a diagonal-hatched block.
Data: figure5_data.csv   Usage: python3 plot_figure5.py
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "figure5_data.csv"))

CONFIGS = [(0, "GPU-only\n(Baseline)"), (3, "Layup\n(LP)"),
           (2, "Layup\n(LP+PP)"), (1, "Layup\n(LP+PP+GB)")]
MODELS = [("small", "S"), ("medium", "M"), ("large", "L")]
C_FWD, C_ZG, C_BWD, C_GN, C_PU = "#D9D9D9", "#70AD47", "#F4A460", "#F4ACAC", "#5B9BD5"

BW = 0.9            # bar width (adjacent within group)
GAP = 1.4          # gap between config groups
GSPAN = 3 * BW + GAP
def xpos(gi, mi): return gi * GSPAN + mi * BW

fig, ax = plt.subplots(figsize=(12, 6.4))
ax2 = ax.twinx()
xticks, xlabels = [], []
mem_x, mem_y = [], []
for gi, (ex, _clab) in enumerate(CONFIGS):
    is_layup = (ex != 0)
    for mi, (mkey, msym) in enumerate(MODELS):
        x = xpos(gi, mi)
        row = df[(df.model == mkey) & (df.exp_type == ex)]
        if row.empty:
            continue
        r = row.iloc[0]
        fwd, bwd, gn, pu, ts = (float(r[k]) for k in ["FWD", "BWD", "gradnorm", "Pupdate", "Train_step"])
        zg = max(0.0, ts - (fwd + bwd + gn + pu))
        b = 0.0
        ax.bar(x, fwd, bottom=b, color=C_FWD, edgecolor="black", linewidth=0.5, width=BW); b += fwd
        ax.bar(x, zg, bottom=b, color=C_ZG, edgecolor="black", linewidth=0.5, width=BW); b += zg
        if is_layup:
            ax.bar(x, bwd, bottom=b, color=C_BWD, edgecolor=C_PU, hatch="////",
                   linewidth=0.5, width=BW); b += bwd
        else:
            ax.bar(x, bwd, bottom=b, color=C_BWD, edgecolor="black", linewidth=0.5, width=BW); b += bwd
        ax.bar(x, gn, bottom=b, color=C_GN, edgecolor="black", linewidth=0.5, width=BW); b += gn
        ax.bar(x, pu, bottom=b, color=C_PU, edgecolor="black", linewidth=0.5, width=BW); b += pu
        xticks.append(x); xlabels.append(msym)
        mem_x.append(x); mem_y.append(float(r["cal_mem"]))

ax2.plot(mem_x, mem_y, "o", color="red", markersize=9, linestyle="none", zorder=6)

ax.set_xticks(xticks); ax.set_xticklabels(xlabels, fontsize=10)
ax.set_ylim(0, 1600); ax2.set_ylim(0, 14000)
ax.set_xlim(-0.7, 3 * GSPAN + 2 * BW + 0.7)
for gi, (ex, clab) in enumerate(CONFIGS):
    ax.text(xpos(gi, 1), -205, clab, ha="center", va="top", fontsize=11, fontweight="bold")
ax.text(-0.9, -205, "Model size =", ha="right", va="top", fontsize=10)

# (red annotation text/arrows removed)

ax.set_ylabel("Time(ms)", fontsize=13, fontweight="bold")
ax2.set_ylabel("Memory Usage (MB)", fontsize=13, fontweight="bold")
legend_items = [Patch(fc=C_FWD, ec="k", label="FWD"), Patch(fc=C_ZG, ec="k", label="Zerograd"),
                Patch(fc=C_BWD, ec="k", label="BWD"), Patch(fc=C_GN, ec="k", label="Grad Norm"),
                Patch(fc=C_PU, ec="k", label="P_update"),
                Line2D([], [], marker="o", color="red", linestyle="none", label="Mem_usage")]
ax.legend(handles=legend_items, fontsize=10, ncol=3, loc="upper center",
          bbox_to_anchor=(0.5, 1.15), frameon=True, columnspacing=1.2)
ax.set_axisbelow(True); ax.grid(axis="y", color="#dddddd")
plt.subplots_adjust(bottom=0.16, top=0.88)
out = os.path.join(HERE, "figure5.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)
