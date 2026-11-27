from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, recall_score, precision_score, f1_score
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "val.csv")

# 1 = bad credit (the class we want to catch)
y_train = 1 - train_df["kredit"]
y_val = 1 - val_df["kredit"]
X_train = train_df.drop(columns=["kredit"])
X_val = val_df.drop(columns=["kredit"])

NUMERIC = ["laufzeit", "hoehe", "alter"]
CATEGORICAL = [c for c in X_train.columns if c not in NUMERIC]

def evaluate(name, y_true, y_pred, y_prob=None):
    auc = roc_auc_score(y_true, y_prob) if y_prob is not None else float("nan")
    print(f"{name:20s} AUC={auc:.3f}  "
          f"Recall={recall_score(y_true, y_pred):.3f}  "
          f"Precision={precision_score(y_true, y_pred):.3f}  "
          f"F1={f1_score(y_true, y_pred):.3f}")

# 1) Rule baseline: refuse if credit history is bad (check codes in codetable.txt)
rule_pred = X_val["moral"].isin([0, 1]).astype(int)
evaluate("Rule baseline", y_val, rule_pred)

# 2) Logistic Regression
preprocess = ColumnTransformer([
    ("num", StandardScaler(), NUMERIC),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
])
lr = Pipeline([
    ("prep", preprocess),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
])
lr.fit(X_train, y_train)
evaluate("Logistic Regression", y_val, lr.predict(X_val), lr.predict_proba(X_val)[:, 1])

# 3) XGBoost
xgb = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                    scale_pos_weight=490 / 210, random_state=42,
                    eval_metric="logloss")
xgb.fit(X_train, y_train)
evaluate("XGBoost", y_val, xgb.predict(X_val), xgb.predict_proba(X_val)[:, 1])

joblib.dump(lr, MODEL_DIR / "logreg.joblib")
joblib.dump(xgb, MODEL_DIR / "xgboost.joblib")
print("Models saved.")