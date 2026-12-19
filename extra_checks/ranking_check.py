# Checks for the model ranking in Section 5.4 (how close the top three models are).
# Uses only the saved results in outputs/, so no data download is needed:
#   outputs/cv_results_by_fold.csv       per-fold cross-validation TSS
#   outputs/test_results_partition5.csv  confusion counts on partition 5
# The 95% interval treats every test window as independent. The windows overlap and
# come from 103 regions, so the real intervals are wider than these.
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "outputs"
cv = pd.read_csv(OUT / "cv_results_by_fold.csv")
test = pd.read_csv(OUT / "test_results_partition5.csv").set_index("model")

lines = []
fold_tss = cv.pivot(index="validate on", columns="model", values="TSS")
top = ["Catch22 (2k sample)", "DrCIF", "MUSE"]
lines.append("Cross-validation TSS by fold (top three models):")
lines.append(fold_tss[top].round(3).to_string())
for a, b in [("Catch22 (2k sample)", "DrCIF"), ("Catch22 (2k sample)", "MUSE"), ("DrCIF", "MUSE")]:
    diff = (fold_tss[a] - fold_tss[b]).round(3)
    lines.append(f"{a} minus {b}, per fold: {diff.tolist()}  ({int((diff > 0).sum())} of 4 folds higher)")

lines.append("")
lines.append("Test TSS on partition 5 with a 95% interval (windows treated as independent):")
for name, r in test.iterrows():
    recall = r.TP / (r.TP + r.FN)
    far = r.FP / (r.FP + r.TN)
    tss = recall - far
    se = np.sqrt(recall * (1 - recall) / (r.TP + r.FN) + far * (1 - far) / (r.FP + r.TN))
    lines.append(f"  {name:24s} TSS {tss:.3f}  95% interval {tss - 1.96 * se:.3f} to {tss + 1.96 * se:.3f}  (+/- {1.96 * se:.3f})")

text = "\n".join(lines)
print(text)
(OUT / "ranking_check_output.txt").write_text(text + "\n")
