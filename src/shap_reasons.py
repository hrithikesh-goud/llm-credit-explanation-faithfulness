from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_auc_score, recall_score, precision_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# English names (Groemping 2019 code table) - used in reports and LLM prompts
ENGLISH = {
    "laufkont": "checking account status", "laufzeit": "loan duration (months)",
    "moral": "credit history", "verw": "loan purpose", "hoehe": "credit amount",
    "sparkont": "savings", "beszeit": "employment duration",
    "rate": "installment rate", "famges": "personal status and sex",
    "buerge": "other debtors / guarantors", "wohnzeit": "years at residence",
    "verm": "property", "alter": "age", "weitkred": "other installment plans",
    "wohn": "housing", "bishkred": "number of existing credits", "beruf": "job",
    "pers": "people liable", "telef": "telephone", "gastarb": "foreign worker",
}

train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")
X_train = train_df.drop(columns=["kredit"])
X_test = test_df.drop(columns=["kredit"])
y_test = 1 - test_df["kredit"]
FEATURES = list(X_train.columns)

lr = joblib.load(MODEL_DIR / "logreg.joblib")
xgb = joblib.load(MODEL_DIR / "xgboost.joblib")

# ---- Final test evaluation: done ONCE ----
print("TEST SET RESULTS (used once)")
rule_pred = X_test["moral"].isin([0, 1]).astype(int)
print(f"Rule baseline        Recall={recall_score(y_test, rule_pred):.3f}  "
      f"Precision={precision_score(y_test, rule_pred):.3f}  F1={f1_score(y_test, rule_pred):.3f}")
for name, model in [("Logistic Regression", lr), ("XGBoost", xgb)]:
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    print(f"{name:20s} AUC={roc_auc_score(y_test, prob):.3f}  "
          f"Recall={recall_score(y_test, pred):.3f}  "
          f"Precision={precision_score(y_test, pred):.3f}  F1={f1_score(y_test, pred):.3f}")

# ---- SHAP on the chosen model (Logistic Regression) ----
def predict_bad(X):
    return lr.predict_proba(pd.DataFrame(X, columns=FEATURES))[:, 1]

background = X_train.sample(100, random_state=42)
explainer = shap.Explainer(predict_bad, background, feature_names=FEATURES)
print("Computing SHAP values... (1-3 minutes)")
shap_values = explainer(X_test)

probs = predict_bad(X_test)
rows = []
for i in range(len(X_test)):
    vals = shap_values.values[i]
    top3 = np.argsort(-np.abs(vals))[:3]
    row = {
        "applicant_id": i,
        "prob_bad": round(probs[i], 3),
        "pred_bad": int(probs[i] >= 0.5),
        "true_bad": int(y_test.iloc[i]),
    }
    for rank, j in enumerate(top3, start=1):
        row[f"shap{rank}_feature"] = FEATURES[j]
        row[f"shap{rank}_name"] = ENGLISH[FEATURES[j]]
        row[f"shap{rank}_value"] = round(vals[j], 4)
        row[f"shap{rank}_direction"] = "raises risk" if vals[j] > 0 else "lowers risk"
    rows.append(row)

out = pd.DataFrame(rows)
out.to_csv(RESULTS_DIR / "shap_top3.csv", index=False)
pd.DataFrame(shap_values.values, columns=FEATURES).to_csv(RESULTS_DIR / "shap_all_values.csv", index=False)
print(out.head())
print("Saved results/shap_top3.csv")