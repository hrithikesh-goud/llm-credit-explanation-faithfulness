from pathlib import Path
import numpy as np
import pandas as pd
from features import ENGLISH

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

llm = pd.read_csv(RESULTS_DIR / "llm_explanations.csv")
llm = llm.drop_duplicates(["applicant_id", "model", "condition"], keep="last")
shap_all = pd.read_csv(RESULTS_DIR / "shap_all_values.csv")
FEATURES = list(ENGLISH.keys())


def topk(i, k):
    """Set of the k most important SHAP features for applicant i."""
    return set(shap_all.iloc[i].abs().nlargest(k).index)


def faith(i, feats, k):
    feats = list(dict.fromkeys(feats))          # remove repeats, keep order
    if not feats:
        return 0.0
    return sum(f in topk(i, k) for f in feats) / len(feats)


def split(x):
    return [] if pd.isna(x) or x == "" else str(x).split("|")


rows = []
for k in (3, 5):
    for _, r in llm.iterrows():
        rows.append({"model": r["model"], "condition": r["condition"], "k": k,
                     "faith": faith(int(r["applicant_id"]), split(r["llm_features"]), k)})
    rng = np.random.default_rng(42)              # same random baseline as evaluate.py
    for i in range(len(shap_all)):
        feats = list(rng.choice(FEATURES, 3, replace=False))
        rng.choice(["raises risk", "lowers risk"], 3)   # keep the same random sequence
        rows.append({"model": "random", "condition": "baseline", "k": k,
                     "faith": faith(i, feats, k)})

res = pd.DataFrame(rows)
table = res.pivot_table(index=["model", "condition"], columns="k", values="faith").round(3)
table.columns = ["faith_top3", "faith_top5"]
table.to_csv(RESULTS_DIR / "sensitivity_topk.csv")
print(table)