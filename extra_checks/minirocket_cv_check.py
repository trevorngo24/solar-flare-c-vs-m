# Reruns the MiniRocket cross-validation (all undersampled training files, Table 5 row "MiniRocket, All")
# so that it uses the same aeon version as its final test on partition 5.
# Same folds, undersampling, scaling and seed as SWAN-SF_all_regions_C_vs_M.ipynb.
# Run from anywhere:  python extra_checks/minirocket_cv_check.py
# Saves outputs/minirocket_cv_check.csv
import sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import aeon, sklearn
from aeon.classification.convolution_based import MiniRocketClassifier

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "outputs"
# The notebook saves the loaded partitions in outputs/cache (next to the notebook that created it)
CANDIDATES = [OUT / "cache", REPO.parent / "outputs" / "cache"]
CACHE = next((c for c in CANDIDATES if (c / "partition1_CM.npz").exists()), None)
if CACHE is None:
    sys.exit("Could not find outputs/cache/partition1_CM.npz. Run SWAN-SF_all_regions_C_vs_M.ipynb first.")
SEED = 0
print(f"aeon {aeon.__version__} | scikit-learn {sklearn.__version__} | numpy {np.__version__}")
print(f"data: {CACHE}\n")

Xs, ms = [], []
for p in range(1, 5):
    d = np.load(CACHE / f"partition{p}_CM.npz", allow_pickle=True)
    Xs.append(d["X"]); ms.append(pd.DataFrame(d["meta"].tolist(), columns=d["cols"].tolist()))
X = np.concatenate(Xs); meta = pd.concat(ms, ignore_index=True)
meta["partition"] = meta.partition.astype(int); y = meta.y.astype(int).to_numpy()

def undersample(idx, seed=SEED):
    rng = np.random.default_rng(seed)
    c, m = idx[y[idx] == 0], idx[y[idx] == 1]
    return np.sort(np.concatenate([rng.choice(c, size=min(len(c), len(m)), replace=False), m]))

def rescale(A, B):
    mu = np.nanmean(A.astype(np.float64), axis=(0, 2), keepdims=True)
    sd = np.nanstd(A.astype(np.float64), axis=(0, 2), keepdims=True) + 1e-12
    f = lambda Z: np.nan_to_num((Z.astype(np.float64) - mu) / sd, nan=0.0)
    return f(A), f(B)

old = pd.read_csv(OUT / "cv_results_by_fold.csv")
old = old[old.model == "MiniRocket"].set_index("validate on")

rows = []
for v in [1, 2, 3, 4]:
    train_parts = [p for p in [1, 2, 3, 4] if p != v]
    tr = undersample(np.where(meta.partition.isin(train_parts))[0])
    va = np.where(meta.partition == v)[0]
    Xtr, Xva = rescale(X[tr], X[va])
    t = time.time()
    pred = MiniRocketClassifier(random_state=SEED, n_jobs=-1).fit(Xtr, y[tr]).predict(Xva)
    yt = y[va]
    tp = int(((pred == 1) & (yt == 1)).sum()); fn = int(((pred == 0) & (yt == 1)).sum())
    fp = int(((pred == 1) & (yt == 0)).sum()); tn = int(((pred == 0) & (yt == 0)).sum())
    recall, far = tp / (tp + fn), fp / (fp + tn)
    hss = 2 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))
    rows.append({"validate on": v, "train files": len(tr), "TSS": round(recall - far, 4), "HSS": round(hss, 4),
                 "recall": round(recall, 4), "false alarm rate": round(far, 4), "TP": tp, "FN": fn, "FP": fp, "TN": tn,
                 "TSS in paper (aeon 1.3)": old.loc[v, "TSS"], "seconds": round(time.time() - t)})
    print(f"fold {v}: TSS {recall - far:.3f}  (paper: {old.loc[v, 'TSS']:.3f})  recall {recall:.3f}  "
          f"false alarms {far:.3f}  [{time.time() - t:.0f} s]", flush=True)

df = pd.DataFrame(rows)
df.insert(0, "aeon", aeon.__version__)
df.to_csv(OUT / "minirocket_cv_check.csv", index=False)
print(f"\nMean TSS {df.TSS.mean():.3f} +/- {df.TSS.std():.3f}   (paper: 0.27 +/- 0.04)")
print(f"Mean recall {df.recall.mean():.3f}, mean false alarm rate {df['false alarm rate'].mean():.3f}")
print(f"Saved {OUT / 'minirocket_cv_check.csv'}")
