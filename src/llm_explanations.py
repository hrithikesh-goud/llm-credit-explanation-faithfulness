import json
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path
import pandas as pd
from features import ENGLISH, describe

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
OUT = RESULTS_DIR / "llm_explanations.csv"

test_df = pd.read_csv(DATA_DIR / "test.csv")
shap_df = pd.read_csv(RESULTS_DIR / "shap_top3.csv")

MODELS = ["llama3.2:1b", "llama3.2:3b"]
CONDITIONS = ["no_shap", "with_shap"]
N = int(sys.argv[1]) if len(sys.argv) > 1 else len(test_df)   # e.g. "python ... 5" for a test run

NAME_TO_COL = {name.lower(): col for col, name in ENGLISH.items()}
FEATURE_LIST = ", ".join(ENGLISH.values())


def build_prompt(i, condition):
    s = shap_df.iloc[i]
    decision = "HIGH RISK (likely to default)" if s["pred_bad"] == 1 else "LOW RISK (likely to repay)"
    prompt = (
        "You are a bank assistant explaining a credit decision to a loan officer.\n"
        f"A credit risk model assessed this applicant as {decision}, "
        f"with a {s['prob_bad']:.0%} probability of default.\n\n"
        f"Applicant details:\n{describe(test_df.iloc[i])}\n\n"
    )
    if condition == "with_shap":
        prompt += "The model's own top 3 factors (from SHAP analysis) were:\n"
        for r in (1, 2, 3):
            prompt += f"{r}. {s[f'shap{r}_name']} ({s[f'shap{r}_direction']})\n"
        prompt += "\n"
    prompt += (
        "Give the 3 most important reasons for the model's decision.\n"
        f"Each reason's feature must be exactly one of: {FEATURE_LIST}.\n"
        "Each direction must be either \"raises risk\" or \"lowers risk\".\n"
        "Reply only with JSON in this format:\n"
        '{"reasons": [{"feature": "...", "direction": "..."}, '
        '{"feature": "...", "direction": "..."}, {"feature": "...", "direction": "..."}], '
        '"explanation": "2-3 plain English sentences for the loan officer"}'
    )
    return prompt


def ask_ollama(model, prompt, retries=3):
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0, "seed": 42},
    }).encode()
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request("http://localhost:11434/api/generate",
                                         data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(resp.read())["response"]
        except urllib.error.HTTPError as e:
            print(f"   Ollama error {e.code}: {e.read().decode()[:200]} (attempt {attempt})")
        except Exception as e:
            print(f"   Error: {e} (attempt {attempt})")
        time.sleep(10)          # wait 10 seconds, then try again
    return None                 # gave up after 3 tries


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


# Resume support: skip anything already done if the script was stopped
rows, done = [], set()
if OUT.exists():
    rows = pd.read_csv(OUT).to_dict("records")
    done = {(r["applicant_id"], r["model"], r["condition"]) for r in rows}

for model in MODELS:                      # finish all of 1b, then all of 3b
    for i in range(N):
        for cond in CONDITIONS:
            if (i, model, cond) in done:
                continue
            t0 = time.time()
            raw = ask_ollama(model, build_prompt(i, cond))
            secs = time.time() - t0
            if raw is None:
                print(f"{i:3d} {model:12s} {cond:9s} FAILED - will retry on next run")
                continue          # not saved, so the next run tries it again
            feats, dirs, expl, err = parse(raw)
            rows.append({
                "applicant_id": i, "model": model, "condition": cond,
                "llm_features": "|".join(feats), "llm_directions": "|".join(dirs),
                "explanation": expl, "parse_error": err,
                "seconds": round(secs, 1), "raw": raw,
            })
            print(f"{i:3d} {model:12s} {cond:9s} {secs:5.1f}s  {feats}")
        pd.DataFrame(rows).to_csv(OUT, index=False)   # save after every applicant

print(f"Done. Saved {OUT}")