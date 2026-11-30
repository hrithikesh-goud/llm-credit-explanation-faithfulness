import json
import time
import urllib.request
import urllib.error
from pathlib import Path
import numpy as np
import pandas as pd
from features import ENGLISH, CODES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
OUT = RESULTS_DIR / "llm_shuffled.csv"

test_df = pd.read_csv(DATA_DIR / "test.csv")
shap_df = pd.read_csv(RESULTS_DIR / "shap_top3.csv")
MODELS = ["llama3.2:1b", "llama3.2:3b"]
FEATURES = list(ENGLISH.keys())
NAME_TO_COL = {name.lower(): col for col, name in ENGLISH.items()}
FEATURE_LIST = ", ".join(ENGLISH.values())


def feature_order(i):
    """Random but fixed order of the 20 features for applicant i (same for both models)."""
    rng = np.random.default_rng(1000 + i)
    return list(rng.permutation(FEATURES))


def describe_in_order(row, cols):
    lines = []
    for col in cols:
        v = int(row[col])
        if col == "laufzeit":
            text = f"{v} months"
        elif col == "hoehe":
            text = f"{v} DM"
        elif col == "alter":
            text = f"{v} years"
        else:
            text = CODES[col].get(v, f"code {v}")
        lines.append(f"- {ENGLISH[col]}: {text}")
    return "\n".join(lines)


def build_prompt(i, cols):
    s = shap_df.iloc[i]
    decision = "HIGH RISK (likely to default)" if s["pred_bad"] == 1 else "LOW RISK (likely to repay)"
    return (
        "You are a bank assistant explaining a credit decision to a loan officer.\n"
        f"A credit risk model assessed this applicant as {decision}, "
        f"with a {s['prob_bad']:.0%} probability of default.\n\n"
        f"Applicant details:\n{describe_in_order(test_df.iloc[i], cols)}\n\n"
        "Give the 3 most important reasons for the model's decision.\n"
        f"Each reason's feature must be exactly one of: {FEATURE_LIST}.\n"
        "Each direction must be either \"raises risk\" or \"lowers risk\".\n"
        "Reply only with JSON in this format:\n"
        '{"reasons": [{"feature": "...", "direction": "..."}, '
        '{"feature": "...", "direction": "..."}, {"feature": "...", "direction": "..."}], '
        '"explanation": "2-3 plain English sentences for the loan officer"}'
    )


def ask_ollama(model, prompt, retries=3):
    body = json.dumps({"model": model, "prompt": prompt, "stream": False, "format": "json",
                       "options": {"temperature": 0, "seed": 42}}).encode()
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request("http://localhost:11434/api/generate", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(resp.read())["response"]
        except urllib.error.HTTPError as e:
            print(f"   Ollama error {e.code}: {e.read().decode()[:200]} (attempt {attempt})")
        except Exception as e:
            print(f"   Error: {e} (attempt {attempt})")
        time.sleep(10)
    return None


def parse(text):
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return [], [], "", True
    feats, dirs = [], []
    for r in data.get("reasons", [])[:3]:
        if isinstance(r, dict):
            name = str(r.get("feature", "")).strip().lower()
            feats.append(NAME_TO_COL.get(name, "INVALID:" + name))
            dirs.append(str(r.get("direction", "")).strip().lower())
    return feats, dirs, str(data.get("explanation", "")), False


rows, done = [], set()
if OUT.exists():
    rows = pd.read_csv(OUT).to_dict("records")
    done = {(r["applicant_id"], r["model"]) for r in rows}

for model in MODELS:
    for i in range(len(test_df)):
        if (i, model) in done:
            continue
        cols = feature_order(i)
        t0 = time.time()
        raw = ask_ollama(model, build_prompt(i, cols))
        secs = time.time() - t0
        if raw is None:
            print(f"{i:3d} {model:12s} FAILED - will retry on next run")
            continue
        feats, dirs, expl, err = parse(raw)
        rows.append({"applicant_id": i, "model": model, "condition": "no_shap_shuffled",
                     "first3": "|".join(cols[:3]), "llm_features": "|".join(feats),
                     "llm_directions": "|".join(dirs), "explanation": expl,
                     "parse_error": err, "seconds": round(secs, 1), "raw": raw})
        print(f"{i:3d} {model:12s} {secs:5.1f}s  first3={cols[:3]}  llm={feats}")
        pd.DataFrame(rows).to_csv(OUT, index=False)

print(f"Done. Saved {OUT}")