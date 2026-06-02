#!/usr/bin/env python3
"""Figure 7: Training-loss comparison Baseline (blue) vs LayUp (red) on
   tinyshakespeare, GPT-2 Small / Medium / Large.

Data: figure7_data.csv  (dataset,model_size,method,step,loss,loss_smoothed)
      produced by run_figure7.sh
Usage: python3 plot_figure7.py
"""
import os
import pandas as pd
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "figure7_data.csv"))

MODELS = [("124M", "Small"), ("355M", "Medium"), ("774M", "Large")]
COLORS = {"baseline": "#1f5fb0", "LayUp": "#c01515"}

fig, axes = plt.subplots(1, len(MODELS), figsize=(13, 3.6), squeeze=False)
for c, (mid, mlabel) in enumerate(MODELS):
    ax = axes[0][c]
    sub = df[df.model_size == mid]
    for method in ["baseline", "LayUp"]:
        s = sub[sub.method == method].sort_values("step")
        if s.empty:
            continue
        y = s["loss_smoothed"] if "loss_smoothed" in s else s["loss"]
        ax.plot(s["step"], y, color=COLORS[method], linewidth=1.2,
                label=("Baseline" if method == "baseline" else "LayUp"))
    ax.set_title(mlabel, fontsize=13, fontweight="bold")
    if c == 0:
        ax.set_ylabel("Training Loss", fontsize=11)
        ax.legend(fontsize=10)
    ax.set_xlabel("Training Step", fontsize=11)
    ax.grid(alpha=0.3)

plt.suptitle("Figure 7: Training Loss — Baseline vs LayUp (tinyshakespeare)",
             fontsize=14, fontweight="bold")
plt.tight_layout()
out = os.path.join(HERE, "figure7.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)
