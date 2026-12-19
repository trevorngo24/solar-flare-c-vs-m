# Redraws Figures 1 and 2 of the paper (Experiment 1) with "split by active region" labels.
# The notebook SWAN-SF_ml_baseline.ipynb calls this split the "sunspot split".
# Run from anywhere:  python extra_checks/redraw_experiment1_figures.py
# Reads outputs/ml_baseline_results.csv; saves outputs/figure1_split_comparison.png and
# outputs/figure2_flagged_by_class.png
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().parent.parent / "outputs"
BLUE, ORANGE, INK = "#2a78d6", "#eb6834", "#52514e"   # same colours as the paper's other figures
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
                     "savefig.dpi": 400, "savefig.bbox": "tight"})

# Figure 1: mean TSS over five folds, error bars = standard deviation over the folds
res = pd.read_csv(OUT / "ml_baseline_results.csv", header=[0, 1], index_col=[0, 1])["TSS"]
order = ["Always 'no flare'", "Logistic regression", "Random forest", "SVM"]
names = ["Always \"no flare\"\n(reference rule,\nnot a model)", "Logistic\nregression", "Random\nforest",
         "Support vector\nmachine"]
rand = res.xs("Random split", level="split").reindex(order)
region = res.xs("Sunspot split", level="split").reindex(order)   # "Sunspot split" = split by active region
x = np.arange(len(order)); w = 0.36
fig, ax = plt.subplots(figsize=(6.5, 3.47))
ek = {"ecolor": INK, "lw": 0.9}
ax.bar(x - w / 2, rand["mean"], w, yerr=rand["std"], color=BLUE, capsize=2.5, error_kw=ek, label="Random split")
ax.bar(x + w / 2, region["mean"], w, yerr=region["std"], color=ORANGE, hatch="///", edgecolor="white", linewidth=0,
       capsize=2.5, error_kw=ek, label="Split by active region")
for xx in (x[0] - w / 2, x[0] + w / 2):   # visible stubs for the zero-height bars
    ax.plot([xx - w / 2 + 0.02, xx + w / 2 - 0.02], [0.004, 0.004], color=INK, lw=1.2)
rf = order.index("Random forest")
# 0.91 as in Table 3: the CSV stores 0.915 rounded to 3 decimals, and the unrounded value rounds to 0.91
ax.text(x[rf] - w / 2, rand["mean"].iloc[rf] + rand["std"].iloc[rf] + 0.03, "0.91", ha="center", fontsize=8, color=INK)
ax.text(x[rf] + w / 2, region["mean"].iloc[rf] + region["std"].iloc[rf] + 0.03, f"{region['mean'].iloc[rf]:.2f}",
        ha="center", fontsize=8, color=INK)
ax.set_xticks(x); ax.set_xticklabels(names)
ax.set_ylabel("TSS (1 = perfect, 0 = no skill)"); ax.set_ylim(0, 1.0)
ax.set_title("Every trained model scores lower on active regions it has not seen", pad=22)
ax.legend(loc="lower left", ncol=2, bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2)
fig.savefig(OUT / "figure1_split_comparison.png"); plt.close(fig)

# Figure 2: share of windows that logistic regression flagged as M/X under the split by active region,
# by the largest flare in the next 24 h. Values (in %) as printed by SWAN-SF_ml_baseline.ipynb, cell 26.
vals = np.array([2.5, 12.9, 39.7, 80.7, 82.4])
fig, ax = plt.subplots(figsize=(6.5, 3.25))
ax.bar(np.arange(5), vals, width=0.6, color=[BLUE] * 3 + [ORANGE] * 2, hatch=[""] * 3 + ["///"] * 2,
       edgecolor="white", linewidth=0)
for i, lab in [(0, "2.5%"), (1, "13%"), (2, "40%")]:
    ax.text(i, vals[i] + 2, lab, ha="center", fontsize=8, color=INK)
ax.legend(handles=[Patch(facecolor=BLUE, label="False alarm (no M/X flare followed)"),
                   Patch(facecolor=ORANGE, hatch="///", edgecolor="white", label="Caught flare (M/X followed)")],
          loc="upper left")
ax.set_xticks(np.arange(5)); ax.set_xticklabels(["Flare-quiet\n(FQ)", "B", "C", "M", "X"])
ax.set_xlabel("Largest flare in the next 24 hours")
ax.set_ylabel("Windows flagged as M/X (%)"); ax.set_ylim(0, 100)
ax.set_title("Logistic regression, split by active region: windows before C-class flares\n"
             "are flagged far more often than flare-quiet or B-class windows")
fig.savefig(OUT / "figure2_flagged_by_class.png"); plt.close(fig)
print("Saved", OUT / "figure1_split_comparison.png", "and", OUT / "figure2_flagged_by_class.png")
