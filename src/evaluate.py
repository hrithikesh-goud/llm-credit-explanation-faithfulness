from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from features import ENGLISH

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

llm = pd.read_csv(RESULTS_DIR / "llm_explanations.csv")
llm = llm.drop_duplicates(["applicant_id", "model", "condition"], keep="last")
shap_top = pd.read_csv(RESULTS_DIR / "shap_top3.csv")
shap_all = pd.read_csv(RESULTS_DIR / "shap_all_values.csv")
FEATURES = list(ENGLISH.keys())
EPS = 1e-6   # SHAP values smaller than this = feature had no effect


def score(i, feats, dirs):
    """Score one explanation for applicant i against the SHAP answer key."""
    s = shap_top.iloc[i]
    top3 = [s[f"shap{r}_feature"] for r in (1, 2, 3)]
    top3_dir = {s[f"shap{r}_feature"]: s[f"shap{r}_direction"] for r in (1, 2, 3)}

    # remove repeated features (keep the first mention)
    seen, pairs = set(), []
    for f, d in zip(feats, dirs):
        if f not in seen:
            seen.add(f)
            pairs.append((f, d))
    if not pairs:
        return dict(faithfulness=0.0, coverage=0.0, direction_acc=np.nan,
                    hallucination=1.0, fully_faithful=0)

    matched = [(f, d) for f, d in pairs if f in top3]
    faith = len(matched) / len(pairs)
    coverage = len(matched) / 3
    dir_acc = np.mean([d == top3_dir[f] for f, d in matched]) if matched else np.nan

    halluc = 0
    for f, d in pairs:
        if f not in FEATURES:                       # invented feature
            halluc += 1
            continue
        v = shap_all.loc[i, f]
        if abs(v) < EPS:                            # feature had no effect
            halluc += 1
        elif d == "raises risk" and v < 0:          # wrong direction
            halluc += 1
        elif d == "lowers risk" and v > 0:
            halluc += 1
        elif d not in ("raises risk", "lowers risk"):
            halluc += 1
    return dict(faithfulness=faith, coverage=coverage, direction_acc=dir_acc,
                hallucination=halluc / len(pairs), fully_faithful=int(faith == 1.0))


def split(x):
    return [] if pd.isna(x) or x == "" else str(x).split("|")


# ---- Score every LLM explanation ----
records = []
for _, r in llm.iterrows():
    m = score(int(r["applicant_id"]), split(r["llm_features"]), split(r["llm_directions"]))
    m.update(applicant_id=r["applicant_id"], model=r["model"], condition=r["condition"],
             parse_error=r["parse_error"], seconds=r["seconds"])
    records.append(m)

# ---- Random baseline: 3 random features with random directions ----
rng = np.random.default_rng(42)
for i in range(len(shap_top)):
    feats = list(rng.choice(FEATURES, 3, replace=False))
    dirs = list(rng.choice(["raises risk", "lowers risk"], 3))
    m = score(i, feats, dirs)
    m.update(applicant_id=i, model="random", condition="baseline", parse_error=False, seconds=0)
    records.append(m)

scored = pd.DataFrame(records)
scored.to_csv(RESULTS_DIR / "scored_explanations.csv", index=False)


# ---- Summary table with bootstrap 95% CI for faithfulness ----
def boot_ci(x, n=2000, seed=42):
    x = np.asarray(x)
    r = np.random.default_rng(seed)
    means = [r.choice(x, len(x)).mean() for _ in range(n)]
    return np.percentile(means, 2.5), np.percentile(means, 97.5)

rows = []
for (model, cond), g in scored.groupby(["model", "condition"]):
    lo, hi = boot_ci(g["faithfulness"])
    rows.append({
        "model": model, "condition": cond, "n": len(g),
        "faithfulness": g["faithfulness"].mean(), "faith_CI_low": lo, "faith_CI_high": hi,
        "coverage": g["coverage"].mean(), "direction_acc": g["direction_acc"].mean(),
        "hallucination": g["hallucination"].mean(), "fully_faithful": g["fully_faithful"].mean(),
        "parse_error_rate": g["parse_error"].astype(bool).mean(), "avg_seconds": g["seconds"].mean(),
    })
summary = pd.DataFrame(rows).round(3)
summary.to_csv(RESULTS_DIR / "summary.csv", index=False)
print("\n=== SUMMARY ===")
print(summary.to_string(index=False))


# ---- Paired Wilcoxon tests with Holm-Bonferroni correction ----
wide = scored[scored["model"] != "random"].pivot_table(
    index="applicant_id", columns=["model", "condition"], values="faithfulness")

comparisons = [
    ("1B: no_shap vs with_shap", ("llama3.2:1b", "no_shap"), ("llama3.2:1b", "with_shap")),
    ("3B: no_shap vs with_shap", ("llama3.2:3b", "no_shap"), ("llama3.2:3b", "with_shap")),
    ("no_shap: 1B vs 3B", ("llama3.2:1b", "no_shap"), ("llama3.2:3b", "no_shap")),
    ("with_shap: 1B vs 3B", ("llama3.2:1b", "with_shap"), ("llama3.2:3b", "with_shap")),
]
tests = []
for name, a, b in comparisons:
    pair = wide[[a, b]].dropna()
    try:
        stat, p = wilcoxon(pair[a], pair[b])
    except ValueError:          # happens if all differences are zero
        stat, p = np.nan, 1.0
    tests.append({"comparison": name, "mean_A": pair[a].mean(), "mean_B": pair[b].mean(),
                  "W": stat, "p_raw": p})

tests = pd.DataFrame(tests)
order = tests["p_raw"].argsort().values
m = len(tests)
adj = np.empty(m)
running = 0
for rank, idx in enumerate(order):
    running = max(running, (m - rank) * tests.loc[idx, "p_raw"])
    adj[idx] = min(running, 1.0)
tests["p_holm"] = adj
tests["significant_0.05"] = tests["p_holm"] < 0.05
tests = tests.round(4)
tests.to_csv(RESULTS_DIR / "wilcoxon_tests.csv", index=False)
print("\n=== WILCOXON TESTS (Holm-corrected) ===")
print(tests.to_string(index=False))


# ---- Chart: faithfulness and hallucination per condition ----
plot = summary.copy()
plot["label"] = plot["model"].str.replace("llama3.2:", "Llama ") + "\n" + plot["condition"]
x = np.arange(len(plot))
fig, ax = plt.subplots(figsize=(8, 4.5))
err = [plot["faithfulness"] - plot["faith_CI_low"], plot["faith_CI_high"] - plot["faithfulness"]]
ax.bar(x - 0.2, plot["faithfulness"], 0.4, yerr=err, capsize=4, label="Faithfulness (95% CI)")
ax.bar(x + 0.2, plot["hallucination"], 0.4, label="Hallucination rate")
ax.set_xticks(x)
ax.set_xticklabels(plot["label"])
ax.set_ylim(0, 1.05)
ax.set_ylabel("Share of stated reasons")
ax.set_title("Faithfulness of LLM explanations vs SHAP (test set, n=150)")
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "faithfulness_chart.png", dpi=200)
print("\nSaved summary.csv, wilcoxon_tests.csv, scored_explanations.csv, faithfulness_chart.png")