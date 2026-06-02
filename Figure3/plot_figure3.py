#!/usr/bin/env python3
"""Figure 3 (paper style): latency breakdown by memory-allocation combination,
   GPT-2 Small (B=1, T=512). Stacked FWD/BWD/Grad Norm/P_update with a red
   dotted baseline line and +overhead% arrows on each pinned-host bar.
Data: figure3_data.csv   Usage: python3 plot_figure3.py
"""
import os
import pandas as pd
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "figure3_data.csv")).set_index("pe")

LABELS = ["Device Memory\nallocated\n(Baseline, all params)",
          "Pinned Host Memory\nallocated\n(A, W, G, OS)",
          "Pinned Host Memory\nallocated\n(W, G, OS)",
          "Pinned Host Memory\nallocated\n(G, OS)"]
order = [0, 1, 2, 3]
comps = [("FWD", "#D9D9D9"), ("BWD", "#F4A460"),
         ("gradnorm", "#F4ACAC"), ("Pupdate", "#5B9BD5")]
clabels = {"FWD": "FWD", "BWD": "BWD", "gradnorm": "Grad Norm", "Pupdate": "P_update"}

x = range(len(order))
base_total = df.loc[0, "Train_step"]
fig, ax = plt.subplots(figsize=(8.5, 5.2))
bottom = [0.0] * len(order)
for comp, color in comps:
    vals = [df.loc[pe, comp] for pe in order]
    ax.bar(x, vals, bottom=bottom, label=clabels[comp], color=color,
           width=0.6, edgecolor="black", linewidth=0.8)
    bottom = [b + v for b, v in zip(bottom, vals)]

# red dotted baseline line + overhead arrows
ax.axhline(base_total, color="red", linestyle=":", linewidth=1.8, zorder=5)
for i, pe in enumerate(order):
    if pe == 0:
        continue
    total = df.loc[pe, "Train_step"]
    ov = (total - base_total) / base_total * 100
    ax.annotate("", xy=(i, total), xytext=(i, base_total),
                arrowprops=dict(arrowstyle="->", color="red", lw=1.8))
    ax.text(i, total + 12, f"+{ov:.1f}%", ha="center", fontsize=14,
            color="red", fontweight="bold")

ax.set_xticks(list(x))
ax.set_xticklabels(LABELS, fontsize=9.5)
ax.set_ylabel("Time(ms)", fontsize=13)
ax.set_ylim(0, max(bottom) * 1.18)
ax.legend(fontsize=12, ncol=4, loc="upper center", frameon=False,
          bbox_to_anchor=(0.5, 1.12))
ax.set_axisbelow(True)
ax.grid(axis="y", color="#cccccc", linewidth=0.8)
ax.set_xlim(-0.6, len(order) - 0.4)
plt.tight_layout()
out = os.path.join(HERE, "figure3.png")
plt.savefig(out, dpi=200, bbox_inches="tight")
print("saved", out)
