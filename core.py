"""Data preparation, model selection, training and loading (scikit-learn only)."""
from __future__ import annotations

import json
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, VotingClassifier)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from config import (DATA_FILE, GRADE_COLUMNS, METRICS_FILE, MODEL_DIR, NEG_LABEL, PASS_MARK,
                    POS_LABEL, RAW_FEATURE_NAMES, RANDOM_STATE, TARGET, TEST_SIZE)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

SCENARIOS = {"grades": True, "early": False}   # name -> uses G1/G2?
SCENARIO_TITLES = {"grades": "With previous grades (G1, G2)",
                   "early": "Early warning (no grades)"}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_raw() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE, sep=";")
    df.columns = df.columns.str.strip()
    return df


def raw_columns(use_grades: bool) -> list[str]:
    return [c for c in RAW_FEATURE_NAMES if use_grades or c not in GRADE_COLUMNS]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["parent_edu"] = out["Medu"] + out["Fedu"]
    out["alcohol_total"] = out["Dalc"] + out["Walc"]
    out["has_failures"] = (out["failures"] > 0).astype(int)
    if all(c in out.columns for c in GRADE_COLUMNS):
        out["grade_avg"] = (out["G1"] + out["G2"]) / 2
        out["grade_trend"] = out["G2"] - out["G1"]
    return out


def make_xy(raw: pd.DataFrame, use_grades: bool):
    """Features (raw + engineered) and binary target (1 = PASS). G3 is never a feature."""
    X = engineer_features(raw[raw_columns(use_grades)])
    y = (raw["G3"] >= PASS_MARK).astype(int)
    return X, y


def prepare_inference(df: pd.DataFrame, use_grades: bool) -> pd.DataFrame:
    return engineer_features(df[raw_columns(use_grades)])


def validate_input(df: pd.DataFrame, use_grades: bool) -> list[str]:
    need = raw_columns(use_grades)
    problems = [f"Missing column: {c}" for c in need if c not in df.columns]
    if not problems and df[need].isnull().any().any():
        problems.append("Empty values in: " + ", ".join(df[need].columns[df[need].isnull().any()]))
    return problems


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def _preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num = [c for c in X.columns if c not in cat]
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ("num", StandardScaler(), num),
    ])


def _candidates(seed: int) -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=3000, C=0.3, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=250, min_samples_leaf=3,
                                                class_weight="balanced", random_state=seed),
        "Extra Trees": ExtraTreesClassifier(n_estimators=250, min_samples_leaf=3,
                                            class_weight="balanced", random_state=seed),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, max_depth=2,
                                                        learning_rate=0.08, subsample=0.8,
                                                        random_state=seed),
        "SVM (RBF)": CalibratedClassifierCV(SVC(C=1.0, class_weight="balanced"),
                                            method="sigmoid", cv=3),
    }


def _pipe(X, clf) -> Pipeline:
    return Pipeline([("prep", _preprocessor(X)), ("clf", clf)])


def _cv(model, X, y):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=RANDOM_STATE)
    s = cross_validate(model, X, y, cv=cv, n_jobs=1,
                       scoring=["accuracy", "balanced_accuracy", "f1", "roc_auc"])
    return {
        "accuracy": float(s["test_accuracy"].mean()), "accuracy_std": float(s["test_accuracy"].std()),
        "balanced_accuracy": float(s["test_balanced_accuracy"].mean()),
        "f1": float(s["test_f1"].mean()), "roc_auc": float(s["test_roc_auc"].mean()),
    }


def _holdout_metrics(model, Xte, yte) -> dict:
    proba = model.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(yte, proba)
    step = max(1, len(fpr) // 60)
    return {
        "accuracy": float(accuracy_score(yte, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
        "precision_pass": float(precision_score(yte, pred, zero_division=0)),
        "recall_pass": float(recall_score(yte, pred)),
        "f1_pass": float(f1_score(yte, pred)),
        "recall_fail": float(recall_score(yte, pred, pos_label=0)),
        "roc_auc": float(roc_auc_score(yte, proba)),
        "mcc": float(matthews_corrcoef(yte, pred)),
        "confusion_matrix": confusion_matrix(yte, pred, labels=[0, 1]).tolist(),
        "roc_fpr": [round(float(v), 4) for v in fpr[::step]],
        "roc_tpr": [round(float(v), 4) for v in tpr[::step]],
    }


def train_scenario(raw: pd.DataFrame, use_grades: bool, log=print):
    """Compare several models with repeated cross-validation, pick the best, report on a
    hold-out set, then refit the winner on all data. Returns (final_model, info)."""
    X, y = make_xy(raw, use_grades)
    seed = RANDOM_STATE
    cands = _candidates(seed)

    board = [{"model": "Majority class (baseline)",
              **_cv(_pipe(X, DummyClassifier(strategy="most_frequent")), X, y)}]
    for name, clf in cands.items():
        log(f"   cross-validating {name} ...")
        board.append({"model": name, **_cv(_pipe(X, clf), X, y)})

    singles = sorted([b for b in board if b["model"] in cands], key=lambda b: -b["roc_auc"])
    top3 = [b["model"] for b in singles[:3]]
    ens_name = "Soft-voting ensemble (top 3)"
    log(f"   cross-validating {ens_name}: {', '.join(top3)}")
    ens = VotingClassifier([(n, clone(cands[n])) for n in top3], voting="soft")
    board.append({"model": ens_name, **_cv(_pipe(X, ens), X, y)})
    all_models = {**cands, ens_name: ens}

    real = [b for b in board if not b["model"].startswith("Majority")]
    # ROC-AUC is used for selection: with ~2/3 passing students, plain accuracy rewards
    # models that simply predict PASS for everybody.
    best = max(real, key=lambda b: (round(b["roc_auc"], 3), b["accuracy"]))
    best_name = best["model"]
    for b in board:
        b["selected"] = b["model"] == best_name

    # honest hold-out evaluation (model never saw these rows)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SIZE, random_state=seed, stratify=y)
    holdout_model = _pipe(X, clone(all_models[best_name])).fit(Xtr, ytr)
    holdout = _holdout_metrics(holdout_model, Xte, yte)

    log("   computing feature importance ...")
    pi = permutation_importance(holdout_model, Xte, yte, scoring="roc_auc", n_repeats=20,
                                random_state=seed)
    imp = sorted(zip(X.columns, pi.importances_mean, pi.importances_std), key=lambda t: -t[1])
    importance = [{"feature": f, "importance": float(m), "std": float(s)} for f, m, s in imp[:15]]

    final = _pipe(X, clone(all_models[best_name])).fit(X, y)  # deployed model: all data
    info = {
        "use_grades": use_grades,
        "best_model": best_name,
        "leaderboard": board,
        "holdout": holdout,
        "importance": importance,
        "n_students": int(len(X)),
        "n_test": int(len(yte)),
        "pass_rate": float(y.mean()),
        "n_features": int(X.shape[1]),
    }
    return final, info


def train_all(log=print) -> dict:
    """Train both scenarios, save models + metrics into models/."""
    MODEL_DIR.mkdir(exist_ok=True)
    raw = load_raw()
    meta = {"trained_at": datetime.now().isoformat(timespec="seconds"),
            "sklearn_version": sklearn.__version__, "scenarios": {}}
    for key, use_grades in SCENARIOS.items():
        log(f"\n== Scenario: {SCENARIO_TITLES[key]}")
        model, info = train_scenario(raw, use_grades, log)
        joblib.dump(model, MODEL_DIR / f"model_{key}.joblib", compress=3)
        meta["scenarios"][key] = info
        h = info["holdout"]
        log(f"   best: {info['best_model']} | hold-out accuracy {h['accuracy']:.3f} | "
            f"ROC-AUC {h['roc_auc']:.3f}")
    METRICS_FILE.write_text(json.dumps(meta, indent=2))
    return meta


# --------------------------------------------------------------------------
# Loading (self-healing: retrains automatically if the bundled model cannot be used)
# --------------------------------------------------------------------------
def load_meta() -> dict:
    if METRICS_FILE.exists():
        meta = json.loads(METRICS_FILE.read_text())
        if meta.get("sklearn_version") == sklearn.__version__:
            return meta
    return {}


def load_models(log=print):
    """Return (models_by_scenario, meta). Retrains once if files are missing/incompatible."""
    meta = load_meta()
    try:
        if not meta:
            raise FileNotFoundError("no compatible bundled model")
        models = {k: joblib.load(MODEL_DIR / f"model_{k}.joblib") for k in SCENARIOS}
        return models, meta
    except Exception as exc:  # version mismatch, missing/corrupt file ...
        log(f"Bundled model not usable ({exc}); training a fresh one (takes ~1 minute) ...")
        meta = train_all(log)
        models = {k: joblib.load(MODEL_DIR / f"model_{k}.joblib") for k in SCENARIOS}
        return models, meta


def predict_pass_proba(model, raw_df: pd.DataFrame, use_grades: bool) -> np.ndarray:
    return model.predict_proba(prepare_inference(raw_df, use_grades))[:, 1]
