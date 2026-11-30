from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

orig = pd.read_csv(RESULTS_DIR / "llm_explanations.csv")
orig = orig[orig["condition"] == "no_shap"].drop_duplicates(["applicant_id", "model"], keep="last")
shuf = pd.read_csv(RESULTS_DIR / "llm_shuffled.csv").drop_duplicates(["applicant_id", "model"], keep="last")
shap_top = pd.read_csv(RESULTS_DIR / "shap_top3.csv")

INSTRUCTION_FIRST3 = {"laufkont", "laufzeit", "moral"}   # first 3 names in the fixed instruction list


def split(x):
    return [] if pd.isna(x) or x == "" else list(dict.fromkeys(str(x).split("|")))


def faith(i, feats):
    top3 = {shap_top.iloc[i][f"shap{r}_feature"] for r in (1, 2, 3)}
    return sum(f in top3 for f in feats) / len(feats) if feats else 0.0


def share(feats, ref):
    return sum(f in ref for f in feats) / len(feats) if feats else 0.0


rows = []
for name, df in [("original order", orig), ("shuffled order", shuf)]:
    for _, r in df.iterrows():
        i = int(r["applicant_id"])
        feats = split(r["llm_features"])
        listed_first3 = set(split(r["first3"])) if "first3" in r and not pd.isna(r.get("first3")) \
            else INSTRUCTION_FIRST3   # in the original prompt, applicant list = instruction order
        rows.append({
            "model": r["model"], "order": name, "applicant_id": i,
            "faith": faith(i, feats),
            "from_applicant_first3": share(feats, listed_first3),
            "from_instruction_first3": share(feats, INSTRUCTION_FIRST3),
            "answer": "|".join(sorted(feats)),
            "seconds": r["seconds"],
        })
res = pd.DataFrame(rows)

summary = res.groupby(["model", "order"]).agg(
    faithfulness=("faith", "mean"),
    from_applicant_first3=("from_applicant_first3", "mean"),
    from_instruction_first3=("from_instruction_first3", "mean"),
    distinct_answers=("answer", "nunique"),
    median_seconds=("seconds", "median"),
).round(3)
print("=== ROBUSTNESS: ORIGINAL vs SHUFFLED FEATURE ORDER (no SHAP) ===")
print(summary.to_string())

# most common answer per model (shows the 'default answer' behaviour)
print("\n=== MOST COMMON ANSWER (share of applicants) ===")
for (m, o), g in res.groupby(["model", "order"]):
    top = g["answer"].value_counts(normalize=True).head(1)
    print(f"{m:12s} {o:15s} {top.index[0]:35s} {top.iloc[0]:.1%}")

# paired Wilcoxon: does shuffling change faithfulness?
print("\n=== WILCOXON: original vs shuffled faithfulness ===")
for m in res["model"].unique():
    w = res[res["model"] == m].pivot(index="applicant_id", columns="order", values="faith").dropna()
    try:
        stat, p = wilcoxon(w["original order"], w["shuffled order"])
    except ValueError:
        stat, p = np.nan, 1.0
    print(f"{m:12s} mean orig={w['original order'].mean():.3f}  shuffled={w['shuffled order'].mean():.3f}  W={stat}  p={p:.4f}")

summary.to_csv(RESULTS_DIR / "robustness_shuffled.csv")