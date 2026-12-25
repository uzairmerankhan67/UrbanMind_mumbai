"""Leakage-safe severity models: all preprocessing is fitted inside the training split."""
import json, time, hashlib, joblib, pandas as pd
from datetime import datetime
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from .data import ROOT, FEATURES

LOG, MODEL = ROOT / "experiments/history.json", ROOT / "models/best.joblib"

def history():
    return json.loads(LOG.read_text()) if LOG.exists() else []

def train(df, synthetic):
    counts = df.severity.value_counts()
    if len(df) < 100 or len(counts) < 2 or counts.min() < 10:
        raise ValueError("Insufficient data: need 100+ rows, 2+ classes, 10+ rows per class.")
    cols = [c for c in FEATURES if c in df and df[c].notna().any()]
    if not cols:
        raise ValueError("No usable feature columns.")
    X = df[cols].astype(object).where(df[cols].notna(), "unknown").astype(str)
    Xtr, Xte, ytr, yte = train_test_split(X, df.severity, test_size=.25, stratify=df.severity, random_state=42)
    models = {"logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
              "decision_tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
              "random_forest": RandomForestClassifier(60, max_depth=8, class_weight="balanced", random_state=42, n_jobs=1)}
    version = hashlib.sha1(pd.util.hash_pandas_object(df[cols + ["severity"]]).values.tobytes()).hexdigest()[:8]
    runs, best = [], None
    for name, m in models.items():
        start = time.time()
        pipe = Pipeline([("prep", ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), cols)])), ("model", m)]).fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        p, r, f, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
        run = {"id": f"{datetime.now():%Y%m%d%H%M%S}-{name}", "model": name, "dataset_version": version,
               "synthetic": synthetic, "seconds": round(time.time() - start, 2), "features": cols,
               "accuracy": accuracy_score(yte, pred), "precision": p, "recall": r, "f1_macro": f,
               "classes": list(pipe.classes_), "confusion": confusion_matrix(yte, pred, labels=pipe.classes_).tolist(),
               "params": {k: v for k, v in m.get_params().items() if k in ("max_depth", "n_estimators", "C")}}
        runs.append(run)
        if best is None or f > best[0]:
            best = (f, name, pipe)
    # Selected on this test split, so the winner's score is slightly optimistic
    imp = permutation_importance(best[2], Xte, yte, scoring="f1_macro", n_repeats=5, random_state=42)
    MODEL.parent.mkdir(exist_ok=True); LOG.parent.mkdir(exist_ok=True)
    joblib.dump({"pipe": best[2], "name": best[1], "features": cols, "synthetic": synthetic,
                 "importance": dict(zip(cols, imp.importances_mean.tolist()))}, MODEL)
    LOG.write_text(json.dumps(history() + runs, indent=1))
    return runs
