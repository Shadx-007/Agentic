"""
Intel Reliability Classifier, Stratified CV Comparison, Calibration &
Asymmetric Cost-Based Thresholding (`ml/classifier.py`).
"""

from __future__ import annotations

import os
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sim import MP

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "intel_models.joblib",
)

COST_MINE_HIT = 50.0
COST_FILE_MISSED = 30.0
COST_DETOUR_STEP = 1.0


class IntelFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Stateless row-wise feature engineering for intel reports.
    Uses strictly per-row values (zero cross-row statistics), guaranteeing
    zero data leakage across CV folds.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> "IntelFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        age = df["age_hrs"].astype(float)
        corrob = df["corroborations"].astype(float)
        sig = df["signal"].astype(float)
        row = df["row"].astype(float)
        col = df["col"].astype(float)

        df["signal_freshness"] = sig / (age + 1.0)
        df["corrob_x_signal"] = corrob * sig
        df["corrob_per_age"] = corrob / (age + 1.0)
        df["is_stale"] = (age > 24.0).astype(float)
        df["log_age"] = np.log1p(np.maximum(age, 0.0))
        df["dist_from_mp"] = np.abs(row - MP[0]) + np.abs(col - MP[1])
        df["is_corroborated"] = (corrob >= 2).astype(float)
        return df


NUMERIC_COLS = [
    "age_hrs",
    "corroborations",
    "signal",
    "row",
    "col",
    "signal_freshness",
    "corrob_x_signal",
    "corrob_per_age",
    "is_stale",
    "log_age",
    "dist_from_mp",
    "is_corroborated",
]
CATEGORICAL_COLS = ["source", "claim"]


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLS,
            ),
        ],
        remainder="drop",
    )


def _make_clf_pipeline(estimator: BaseEstimator) -> Pipeline:
    return Pipeline(
        [
            ("fe", IntelFeatureEngineer()),
            ("prep", _build_preprocessor()),
            ("clf", estimator),
        ]
    )


def derive_optimal_thresholds(y_true: np.ndarray, oof_probs: np.ndarray) -> Dict[str, Any]:
    """
    Derive optimal probability thresholds analytically and empirically
    under asymmetric mission costs (mine_hit=-50, file_missed=-30, detour=-1).
    """
    c_fp = 25.0
    c_fn = 10.0
    analytical_tau = c_fp / (c_fp + c_fn)

    tau_clear = COST_MINE_HIT / (COST_MINE_HIT + 3.0 * COST_DETOUR_STEP)
    tau_mine = (3.0 * COST_DETOUR_STEP) / (3.0 * COST_DETOUR_STEP + COST_MINE_HIT)
    tau_file = (5.0 * COST_DETOUR_STEP) / (5.0 * COST_DETOUR_STEP + COST_FILE_MISSED)

    taus = np.linspace(0.05, 0.95, 91)
    expected_costs = []
    n = len(y_true)
    for t in taus:
        preds = (oof_probs >= t).astype(int)
        fp = np.sum((preds == 1) & (y_true == 0))
        fn = np.sum((preds == 0) & (y_true == 1))
        expected_costs.append((fp * c_fp + fn * c_fn) / n)

    best_idx = int(np.argmin(expected_costs))
    return {
        "c_fp": c_fp,
        "c_fn": c_fn,
        "analytical_tau": float(analytical_tau),
        "empirical_tau": float(taus[best_idx]),
        "min_expected_cost": float(expected_costs[best_idx]),
        "cost_at_05": float(expected_costs[int(np.argmin(np.abs(taus - 0.5)))]),
        "tau_clear": float(tau_clear),
        "tau_mine": float(tau_mine),
        "tau_file": float(tau_file),
        "sweep_taus": taus.tolist(),
        "sweep_costs": [float(c) for c in expected_costs],
    }


def evaluate_and_fit_classifier(intel_history_path: str) -> Dict[str, Any]:
    """
    Compare 5 classifiers on intel_history.csv using Stratified 5-Fold CV,
    compute OOF ROC-AUC (with 95% bootstrap CI), PR-AUC, Brier score,
    slice metrics, cost thresholds, and fit the best pipeline on all rows.
    """
    ih = pd.read_csv(intel_history_path)
    y = ih["accurate"].astype(int).values
    X = ih.drop(columns=["accurate"])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = {
        "LogisticRegression": _make_clf_pipeline(
            LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        ),
        "RandomForest": _make_clf_pipeline(
            RandomForestClassifier(
                n_estimators=250, max_depth=6, min_samples_leaf=5, random_state=42
            )
        ),
        "GradientBoosting": _make_clf_pipeline(
            GradientBoostingClassifier(
                n_estimators=120, learning_rate=0.05, max_depth=3, random_state=42
            )
        ),
        "Calibrated_GBDT": CalibratedClassifierCV(
            estimator=_make_clf_pipeline(
                GradientBoostingClassifier(
                    n_estimators=120, learning_rate=0.05, max_depth=3, random_state=42
                )
            ),
            method="sigmoid",
            cv=5,
        ),
        "MLPClassifier": _make_clf_pipeline(
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                alpha=0.5,
                max_iter=800,
                early_stopping=True,
                n_iter_no_change=20,
                random_state=42,
            )
        ),
    }

    clf_results: Dict[str, Dict[str, Any]] = {}
    oof_store: Dict[str, np.ndarray] = {}

    for name, model in candidates.items():
        oof_probs = cross_val_predict(model, X, y, cv=skf, method="predict_proba")[:, 1]
        oof_store[name] = oof_probs
        preds_05 = (oof_probs >= 0.5).astype(int)

        rng = np.random.RandomState(42)
        boot_aucs = []
        n = len(y)
        for _ in range(500):
            idx = rng.randint(0, n, n)
            if len(np.unique(y[idx])) < 2:
                continue
            boot_aucs.append(roc_auc_score(y[idx], oof_probs[idx]))
        ci_lo, ci_hi = np.percentile(boot_aucs, [2.5, 97.5])

        clf_results[name] = {
            "roc_auc": float(roc_auc_score(y, oof_probs)),
            "roc_auc_ci95": [float(ci_lo), float(ci_hi)],
            "pr_auc": float(average_precision_score(y, oof_probs)),
            "brier": float(brier_score_loss(y, oof_probs)),
            "f1_at_05": float(f1_score(y, preds_05)),
            "acc_at_05": float(np.mean(preds_05 == y)),
            "confusion_matrix_05": confusion_matrix(y, preds_05).tolist(),
        }

    best_name = max(
        clf_results.keys(),
        key=lambda k: (round(clf_results[k]["roc_auc"], 4), -clf_results[k]["brier"]),
    )
    best_oof = oof_store[best_name]
    thresh_info = derive_optimal_thresholds(y, best_oof)

    slice_metrics: Dict[str, Dict[str, float]] = {}
    for src, grp in ih.groupby("source"):
        idx = grp.index.values
        p = best_oof[idx]
        yt = y[idx]
        slice_metrics[str(src)] = {
            "count": int(len(idx)),
            "true_rate": float(yt.mean()),
            "mean_pred": float(p.mean()),
            "roc_auc": float(roc_auc_score(yt, p)) if len(np.unique(yt)) > 1 else 0.5,
            "brier": float(brier_score_loss(yt, p)),
        }

    best_clf = clone(candidates[best_name])
    best_clf.fit(X, y)

    return {
        "best_clf_name": best_name,
        "clf_model": best_clf,
        "clf_results": clf_results,
        "oof_store": oof_store,
        "y_true": y,
        "thresh_info": thresh_info,
        "slice_metrics": slice_metrics,
    }
