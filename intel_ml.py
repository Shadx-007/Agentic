"""
Intel & ML Pipeline for Operation DEAD DROP (`intel_ml.py`).

Implements:
  1. Calibrated Intel Reliability Classifier (Stratified 5-Fold CV comparing
     LogisticRegression, RandomForest, GradientBoosting, Calibrated GBDT,
     and MLPClassifier) + Asymmetric Cost-Based Thresholding.
  2. Spatial Clustering (DBSCAN + GMM / K-Means) on sigint_pings.csv snapped
     to the 8x8 battlefield grid.
  3. Signal Strength Regression (Linear, Ridge, Polynomial degree=2) on
     ping_calibration.csv + Weighted Grid-Likelihood Trilateration on
     listening_posts.csv.
  4. BayesianBeliefMap fusing all three ML signals with Logic KB hard
     constraints (Rule 1: Sensors Beat Intel) and contradiction detection.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from sim import MP, SIZE, manhattan

Cell = Tuple[int, int]
ALL_CELLS: Tuple[Cell, ...] = tuple(
    (r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)
)

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "intel_models.joblib"
)

# Mission cost constants from rubric
COST_MINE_HIT = 50.0
COST_FILE_MISSED = 30.0
COST_DETOUR_STEP = 1.0


class IntelFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Stateless row-wise feature engineering for intel reports.
    Uses only per-row values (no cross-row statistics), guaranteeing zero
    data leakage across CV folds.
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


def derive_optimal_thresholds(
    y_true: np.ndarray, oof_probs: np.ndarray
) -> Dict[str, Any]:
    """
    Derive optimal probability thresholds analytically and empirically
    under asymmetric mission costs:
      - mine_hit = 50, file_missed = 30, detour_step = 1.
    """
    # Representative mission cost for trusting false intel vs rejecting true intel:
    # A false acceptance (FP) risks severe tactical error (e.g., stepping on a mine
    # or routing into danger, weighted average hazard+detour C_FP = 25.0),
    # whereas a false rejection (FN) misses an intelligence lead (weighted C_FN = 10.0,
    # e.g., detour steps or delayed file localization).
    # Analytical Bayes-optimal threshold: tau* = C_FP / (C_FP + C_FN)
    c_fp = 25.0
    c_fn = 10.0
    analytical_tau = c_fp / (c_fp + c_fn)

    # Claim-specific analytical Bayes-optimal thresholds from exact rubric costs:
    # - CLEAR claim: FP => Mine Hit (50), FN => Extra detour (~3 steps)
    tau_clear = COST_MINE_HIT / (COST_MINE_HIT + 3.0 * COST_DETOUR_STEP)
    # - MINE claim: FP => Avoidance detour (~3 steps), FN => Mine Hit (50)
    tau_mine = (3.0 * COST_DETOUR_STEP) / (3.0 * COST_DETOUR_STEP + COST_MINE_HIT)
    # - FILE claim: FP => Investigation detour (~5 steps), FN => File Missed (30)
    tau_file = (5.0 * COST_DETOUR_STEP) / (5.0 * COST_DETOUR_STEP + COST_FILE_MISSED)

    # Empirical threshold sweep on OOF predictions
    taus = np.linspace(0.05, 0.95, 91)
    expected_costs = []
    n = len(y_true)
    for t in taus:
        preds = (oof_probs >= t).astype(int)
        fp = np.sum((preds == 1) & (y_true == 0))
        fn = np.sum((preds == 0) & (y_true == 1))
        expected_costs.append((fp * c_fp + fn * c_fn) / n)

    best_idx = int(np.argmin(expected_costs))
    empirical_tau = float(taus[best_idx])

    return {
        "c_fp": c_fp,
        "c_fn": c_fn,
        "analytical_tau": float(analytical_tau),
        "empirical_tau": empirical_tau,
        "min_expected_cost": float(expected_costs[best_idx]),
        "cost_at_05": float(expected_costs[int(np.argmin(np.abs(taus - 0.5)))]),
        "tau_clear": float(tau_clear),
        "tau_mine": float(tau_mine),
        "tau_file": float(tau_file),
        "sweep_taus": taus.tolist(),
        "sweep_costs": [float(c) for c in expected_costs],
    }


def train_and_evaluate_models(
    intel_history_path: str,
    ping_cal_path: str,
    save_path: Optional[str] = DEFAULT_MODEL_PATH,
    generate_plots_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Train and cross-validate all ML models on training datasets only
    (intel_history.csv and ping_calibration.csv), compare them fairly with
    identical Stratified 5-Fold / 5-Fold CV splits, and optionally persist
    the winning pipelines and evaluation plots.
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
        oof_probs = cross_val_predict(
            model, X, y, cv=skf, method="predict_proba"
        )[:, 1]
        oof_store[name] = oof_probs
        preds_05 = (oof_probs >= 0.5).astype(int)

        roc = float(roc_auc_score(y, oof_probs))
        pr = float(average_precision_score(y, oof_probs))
        brier = float(brier_score_loss(y, oof_probs))
        f1 = float(f1_score(y, preds_05))
        acc = float(np.mean(preds_05 == y))
        cm = confusion_matrix(y, preds_05).tolist()

        # Bootstrap 95% CI on ROC-AUC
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
            "roc_auc": roc,
            "roc_auc_ci95": [float(ci_lo), float(ci_hi)],
            "pr_auc": pr,
            "brier": brier,
            "f1_at_05": f1,
            "acc_at_05": acc,
            "confusion_matrix_05": cm,
        }

    # Select best model balancing ROC-AUC and calibration (Brier)
    best_name = max(
        clf_results.keys(),
        key=lambda k: (round(clf_results[k]["roc_auc"], 4), -clf_results[k]["brier"]),
    )
    best_oof = oof_store[best_name]
    thresh_info = derive_optimal_thresholds(y, best_oof)

    # Slice metrics by source on OOF predictions of winning classifier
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

    # Fit final winning classifier on full intel_history
    best_clf = clone(candidates[best_name])
    best_clf.fit(X, y)

    # ------------------------------------------------------------------
    # Regression on ping_calibration.csv
    # ------------------------------------------------------------------
    pc = pd.read_csv(ping_cal_path)
    Xr = pc[["strength_dbm", "foliage"]]
    yr = pc["distance"].values
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    reg_candidates = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Poly2_Ridge": Pipeline(
            [
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=1.0)),
            ]
        ),
    }

    reg_results: Dict[str, Dict[str, float]] = {}
    reg_oof_store: Dict[str, np.ndarray] = {}
    for name, mod in reg_candidates.items():
        oof_pred = cross_val_predict(mod, Xr, yr, cv=kf)
        reg_oof_store[name] = oof_pred
        resid = yr - oof_pred
        rmse = float(np.sqrt(np.mean(resid ** 2)))
        mae = float(np.mean(np.abs(resid)))
        ss_res = float(np.sum(resid ** 2))
        ss_tot = float(np.sum((yr - np.mean(yr)) ** 2))
        r2 = 1.0 - ss_res / ss_tot
        reg_results[name] = {"rmse": rmse, "mae": mae, "r2": float(r2)}

    best_reg_name = min(reg_results.keys(), key=lambda k: reg_results[k]["rmse"])
    best_reg_resid_std = float(np.std(yr - reg_oof_store[best_reg_name]))
    best_reg = clone(reg_candidates[best_reg_name])
    best_reg.fit(Xr, yr)

    bundle = {
        "best_clf_name": best_name,
        "clf_model": best_clf,
        "clf_results": clf_results,
        "thresh_info": thresh_info,
        "slice_metrics": slice_metrics,
        "best_reg_name": best_reg_name,
        "reg_model": best_reg,
        "reg_results": reg_results,
        "reg_resid_std": best_reg_resid_std,
    }

    if save_path:
        joblib.dump(bundle, save_path)

    if generate_plots_dir:
        _generate_ml_plots(
            generate_plots_dir, y, oof_store, best_name, thresh_info, pc, reg_oof_store[best_reg_name], best_reg_name
        )

    return bundle


def _generate_ml_plots(
    out_dir: str,
    y_true: np.ndarray,
    oof_store: Dict[str, np.ndarray],
    best_name: str,
    thresh_info: Dict[str, Any],
    pc: pd.DataFrame,
    reg_oof: np.ndarray,
    best_reg_name: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    best_oof = oof_store[best_name]

    # Figure 1: ROC Comparison + Confusion Matrix + Cost Curve (3-panel)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=140)

    # Panel A: ROC Curves
    ax = axes[0]
    for name, probs in oof_store.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc = roc_auc_score(y_true, probs)
        lw = 2.4 if name == best_name else 1.3
        ls = "-" if name == best_name else "--"
        ax.plot(fpr, tpr, linewidth=lw, linestyle=ls, label=f"{name} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], "k:", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("5-Fold OOF ROC Curves")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel B: Confusion Matrix at Empirical Optimal Threshold
    ax = axes[1]
    tau_opt = thresh_info["empirical_tau"]
    cm = confusion_matrix(y_true, (best_oof >= tau_opt).astype(int))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred False (0)", "Pred True (1)"])
    ax.set_yticklabels(["Actual False (0)", "Actual True (1)"])
    ax.set_title(f"{best_name} CM (tau*={tau_opt:.2f})")
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    # Panel C: Cost-Based Threshold Sweep
    ax = axes[2]
    taus = thresh_info["sweep_taus"]
    costs = thresh_info["sweep_costs"]
    ax.plot(taus, costs, color="#1f77b4", linewidth=2.0, label="Expected Cost")
    ax.axvline(tau_opt, color="#d62728", linestyle="--", label=f"Empirical tau*={tau_opt:.2f}")
    ax.axvline(thresh_info["analytical_tau"], color="#2ca02c", linestyle=":", label=f"Analytical tau*={thresh_info['analytical_tau']:.2f}")
    ax.axvline(0.5, color="gray", linestyle="-.", alpha=0.7, label="Naive 0.50")
    ax.set_xlabel("Decision Threshold (tau)")
    ax.set_ylabel("Expected Cost per Report")
    ax.set_title("Asymmetric Cost Thresholding")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ml_classifier_evaluation.png"))
    plt.close(fig)

    # Figure 2: Signal Regression + Practice Map SIGINT Clustering & Trilateration
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=140)

    # Panel A: Calibration Regression Actual vs Predicted
    ax = axes[0]
    ax.scatter(pc["distance"], reg_oof, alpha=0.65, s=22, color="#1f77b4", edgecolors="none")
    lims = [0, max(pc["distance"].max(), reg_oof.max()) + 0.5]
    ax.plot(lims, lims, "r--", linewidth=1.4, label="Ideal y=x")
    rmse = np.sqrt(np.mean((pc["distance"].values - reg_oof) ** 2))
    ax.set_xlabel("True Distance (cells)")
    ax.set_ylabel("OOF Predicted Distance")
    ax.set_title(f"{best_reg_name} (RMSE={rmse:.3f})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panels B & C: Map A and Map B Spatial Priors if maps exist
    base_dir = os.path.dirname(os.path.abspath(__file__))
    for idx, mname in enumerate(["map_A", "map_B"], start=1):
        ax = axes[idx]
        pings_path = os.path.join(base_dir, "maps", mname, "sigint_pings.csv")
        lp_path = os.path.join(base_dir, "maps", mname, "listening_posts.csv")
        if os.path.exists(pings_path) and os.path.exists(lp_path):
            pings = pd.read_csv(pings_path)
            lp = pd.read_csv(lp_path)
            bundle = joblib.load(DEFAULT_MODEL_PATH) if os.path.exists(DEFAULT_MODEL_PATH) else None
            if bundle is not None:
                sig_res = cluster_sigint_pings(pings_path)
                trilat = trilaterate_listening_posts(
                    lp_path, bundle["reg_model"], bundle["reg_resid_std"]
                )
                grid_p = np.zeros((SIZE, SIZE))
                for (r, c), v in trilat["grid_probs"].items():
                    grid_p[r - 1, c - 1] = v
                ax.imshow(grid_p, origin="lower", extent=[0.5, 8.5, 0.5, 8.5], cmap="YlOrRd", alpha=0.85)
                labels = sig_res["labels"]
                noise_mask = labels == -1
                ax.scatter(pings.loc[noise_mask, "x"], pings.loc[noise_mask, "y"], c="gray", s=18, marker="x", label="DBSCAN noise")
                ax.scatter(pings.loc[~noise_mask, "x"], pings.loc[~noise_mask, "y"], c="cyan", edgecolors="black", s=24, label="SIGINT cluster")
                ax.scatter(lp["col"], lp["row"], c="lime", marker="^", s=55, edgecolors="black", label="Listening posts")
                ax.set_xlim(0.5, 8.5)
                ax.set_ylim(0.5, 8.5)
                ax.set_xlabel("Col (x)")
                ax.set_ylabel("Row (y)")
                ax.set_title(f"{mname}: Trilateration + DBSCAN")
                ax.legend(fontsize=6.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ml_spatial_fusion.png"))
    plt.close(fig)


# ----------------------------------------------------------------------
# Spatial Clustering (DBSCAN + GMM) & Trilateration
# ----------------------------------------------------------------------

def cluster_sigint_pings(sigint_path: str) -> Dict[str, Any]:
    """
    Cluster (x=col, y=row) intercepted SIGINT transmissions using DBSCAN
    (tuned via silhouette over candidate eps) and GMM (selected via BIC),
    then snap cluster density onto the 8x8 grid.
    """
    df = pd.read_csv(sigint_path)
    if df.empty:
        uniform = {c: 1.0 / len(ALL_CELLS) for c in ALL_CELLS}
        return {
            "grid_probs": uniform,
            "centroids": [],
            "labels": np.array([]),
            "best_eps": None,
            "n_clusters": 0,
        }

    coords = df[["x", "y"]].values.astype(float)

    # Tune DBSCAN eps on silhouette of non-noise points (with >= 1 non-noise cluster)
    best_eps = 1.1
    best_score = -2.0
    best_labels = np.full(len(coords), -1)

    from sklearn.metrics import silhouette_score

    for eps in (0.7, 0.9, 1.1, 1.3, 1.5):
        db = DBSCAN(eps=eps, min_samples=3).fit(coords)
        lbls = db.labels_
        mask = lbls != -1
        unique_clusters = set(lbls[mask])
        if len(unique_clusters) >= 2 and np.sum(mask) >= 6:
            sc = float(silhouette_score(coords[mask], lbls[mask]))
            if sc > best_score:
                best_score = sc
                best_eps = eps
                best_labels = lbls
        elif len(unique_clusters) == 1 and best_score < -1.0:
            # Prefer a clean single dense hotspot + noise if no 2-cluster split is better
            frac_in = float(np.mean(mask))
            sc = 0.25 * frac_in
            if sc > best_score:
                best_score = sc
                best_eps = eps
                best_labels = lbls

    # Also fit GMM (k in 1..4 by BIC) for smooth density modeling
    best_gmm: Optional[GaussianMixture] = None
    best_bic = float("inf")
    max_k = min(4, len(coords))
    for k in range(1, max_k + 1):
        gmm = GaussianMixture(n_components=k, covariance_type="full", reg_covar=0.15, random_state=42)
        gmm.fit(coords)
        bic = float(gmm.bic(coords))
        if bic < best_bic:
            best_bic = bic
            best_gmm = gmm

    # Snap to 8x8 grid: combine DBSCAN core cluster kernel density + GMM density
    grid_scores: Dict[Cell, float] = {}
    core_points = coords[best_labels != -1] if np.any(best_labels != -1) else coords
    centroids: List[Tuple[float, float, int]] = []
    for cid in sorted(set(best_labels)):
        if cid == -1:
            continue
        pts = coords[best_labels == cid]
        centroids.append((float(pts[:, 0].mean()), float(pts[:, 1].mean()), int(len(pts))))

    # Evaluate Gaussian KDE over DBSCAN clustered pings (x=col, y=row) + GMM log-likelihood
    sigma_ping = 0.75
    grid_arr = np.array([[float(c), float(r)] for (r, c) in ALL_CELLS])  # (x=col, y=row)
    gmm_logp = best_gmm.score_samples(grid_arr) if best_gmm is not None else np.zeros(len(ALL_CELLS))
    gmm_p = np.exp(gmm_logp - np.max(gmm_logp))

    for idx, cell in enumerate(ALL_CELLS):
        r, c = cell
        # Density from DBSCAN non-noise pings (note: x=col, y=row)
        d2 = (core_points[:, 0] - c) ** 2 + (core_points[:, 1] - r) ** 2
        kde_val = float(np.sum(np.exp(-d2 / (2.0 * sigma_ping ** 2))))
        grid_scores[cell] = 0.75 * kde_val + 0.25 * float(gmm_p[idx]) + 1e-4

    total = sum(grid_scores.values())
    grid_probs = {cell: val / total for cell, val in grid_scores.items()}

    return {
        "grid_probs": grid_probs,
        "centroids": centroids,
        "labels": best_labels,
        "best_eps": best_eps,
        "n_clusters": len(centroids),
        "n_noise": int(np.sum(best_labels == -1)),
    }


def trilaterate_listening_posts(
    listening_posts_path: str,
    reg_model: Any,
    resid_std: float,
) -> Dict[str, Any]:
    """
    Predict distance d_hat_i from each listening post using the calibrated
    signal regression model, then compute weighted grid-likelihood
    trilateration over the 8x8 sector.
    """
    lp = pd.read_csv(listening_posts_path)
    if lp.empty:
        uniform = {c: 1.0 / len(ALL_CELLS) for c in ALL_CELLS}
        return {"grid_probs": uniform, "pred_distances": []}

    X_lp = lp[["strength_dbm", "foliage"]]
    d_hats = np.maximum(0.2, reg_model.predict(X_lp))
    sigma = max(0.35, float(resid_std))

    rows = lp["row"].values.astype(float)
    cols = lp["col"].values.astype(float)

    log_liks: Dict[Cell, float] = {}
    max_ll = -float("inf")
    for cell in ALL_CELLS:
        r, c = cell
        dists = np.hypot(r - rows, c - cols)
        ll = -float(np.sum(((dists - d_hats) ** 2) / (2.0 * sigma ** 2)))
        log_liks[cell] = ll
        if ll > max_ll:
            max_ll = ll

    probs = {cell: math.exp(ll - max_ll) for cell, ll in log_liks.items()}
    total = sum(probs.values())
    grid_probs = {cell: p / total for cell, p in probs.items()}

    return {
        "grid_probs": grid_probs,
        "pred_distances": [float(d) for d in d_hats],
        "posts": list(zip(lp["row"].astype(int), lp["col"].astype(int), d_hats)),
    }


# ----------------------------------------------------------------------
# Bayesian Belief Map + Sensor-Beats-Intel Fusion
# ----------------------------------------------------------------------

@dataclass
class ScoredReport:
    report_id: str
    cell: Cell
    claim: str
    source: str
    p_accurate: float
    accepted: bool
    status: str  # "CONSISTENT", "CONTRADICTED", "UNVERIFIED"


class BayesianBeliefMap:
    """
    Maintains live 8x8 mine_belief[r, c] and file_belief[r, c] distributions,
    initialized from ML priors (intel classifier + SIGINT clustering +
    listening-post trilateration) and strictly overridden by Logic KB
    constraints (Rule 1: Sensors Beat Intel).
    """

    def __init__(
        self,
        intel_history_path: str,
        ping_cal_path: str,
        intel_live_path: str,
        sigint_pings_path: str,
        listening_posts_path: str,
        model_path: str = DEFAULT_MODEL_PATH,
    ) -> None:
        if os.path.exists(model_path):
            bundle = joblib.load(model_path)
        else:
            bundle = train_and_evaluate_models(
                intel_history_path, ping_cal_path, save_path=None
            )

        self.clf_model = bundle["clf_model"]
        self.reg_model = bundle["reg_model"]
        self.reg_resid_std = bundle["reg_resid_std"]
        self.thresh_info = bundle["thresh_info"]

        # 1. Score intel_live.csv
        self.reports: List[ScoredReport] = []
        if os.path.exists(intel_live_path):
            live_df = pd.read_csv(intel_live_path)
            if not live_df.empty:
                probs = self.clf_model.predict_proba(live_df)[:, 1]
                for idx, row in live_df.iterrows():
                    p_acc = float(probs[idx])
                    claim = str(row["claim"]).upper()
                    tau = self._claim_threshold(claim)
                    self.reports.append(
                        ScoredReport(
                            report_id=str(row["report_id"]),
                            cell=(int(row["row"]), int(row["col"])),
                            claim=claim,
                            source=str(row["source"]),
                            p_accurate=p_acc,
                            accepted=(p_acc >= tau),
                            status="UNVERIFIED",
                        )
                    )

        # 2. Cluster sigint_pings.csv
        self.sigint_info = cluster_sigint_pings(sigint_pings_path)

        # 3. Trilaterate listening_posts.csv
        self.trilat_info = trilaterate_listening_posts(
            listening_posts_path, self.reg_model, self.reg_resid_std
        )

        # Base priors before KB updates
        self.mine_prior: Dict[Cell, float] = {}
        self.file_prior: Dict[Cell, float] = {}
        self.mine_belief: Dict[Cell, float] = {}
        self.file_belief: Dict[Cell, float] = {}
        self._compute_priors()

    def _claim_threshold(self, claim: str) -> float:
        if claim == "CLEAR":
            return float(self.thresh_info["tau_clear"])
        if claim == "MINE":
            return float(self.thresh_info["tau_mine"])
        if claim == "FILE":
            return float(self.thresh_info["tau_file"])
        return float(self.thresh_info["empirical_tau"])

    def _compute_priors(self) -> None:
        """Compute initial Bayesian log-odds mine_prior and spatial file_prior."""
        base_mine_p = 4.0 / 61.0  # ~4 mines in 61 non-start cells
        base_logit = math.log(base_mine_p / (1.0 - base_mine_p))

        mine_logits: Dict[Cell, float] = {c: base_logit for c in ALL_CELLS}
        for c in ((1, 1), (1, 2), (2, 1)):
            mine_logits[c] = -30.0

        # Base file prior: fuse trilateration (strong physics) + SIGINT clusters
        file_scores: Dict[Cell, float] = {}
        for c in ALL_CELLS:
            if c == MP:
                file_scores[c] = 0.0
                continue
            p_trilat = self.trilat_info["grid_probs"].get(c, 1.0 / 63.0)
            p_sig = self.sigint_info["grid_probs"].get(c, 1.0 / 63.0)
            # Log-linear / weighted geometric + additive fusion for robustness
            file_scores[c] = (0.70 * p_trilat + 0.30 * p_sig) + 1e-5

        # Incorporate non-contradicted intel reports via reliability-weighted Bayes updates
        for rep in self.reports:
            if rep.status == "CONTRADICTED":
                continue
            p_acc = rep.p_accurate
            c = rep.cell
            if c in ((1, 1), (1, 2), (2, 1)) and rep.claim == "MINE":
                rep.status = "CONTRADICTED"
                continue
            if c == MP and rep.claim == "FILE":
                rep.status = "CONTRADICTED"
                continue

            # Weight log-odds update by calibrated probability p_acc
            if rep.claim == "MINE":
                # Even moderate p_acc boosts mine suspicion; clear soft log-odds
                llr = math.log((0.15 + 0.80 * p_acc) / (0.85 - 0.80 * p_acc + 1e-6))
                mine_logits[c] += max(0.0, llr)
            elif rep.claim == "CLEAR":
                # Only reduce mine prior cautiously when p_acc is very high
                if p_acc >= 0.55:
                    mine_logits[c] -= 1.2 * (p_acc - 0.45)
            elif rep.claim == "FILE":
                if rep.accepted:
                    file_scores[c] *= 1.0 + 3.0 * p_acc

        for c in ALL_CELLS:
            if c in ((1, 1), (1, 2), (2, 1)):
                self.mine_prior[c] = 0.0
            else:
                lg = max(-15.0, min(15.0, mine_logits[c]))
                self.mine_prior[c] = 1.0 / (1.0 + math.exp(-lg))

        f_sum = sum(file_scores.values()) or 1.0
        self.file_prior = {c: v / f_sum for c, v in file_scores.items()}
        self.mine_belief = dict(self.mine_prior)
        self.file_belief = dict(self.file_prior)

    def update_from_kb(
        self,
        proven_safe: Iterable[Cell],
        proven_mines: Iterable[Cell],
        file_candidates: Iterable[Cell],
        mine_posteriors: Dict[Cell, float],
    ) -> List[ScoredReport]:
        """
        Enforce Rule 1 (Sensors Beat Intel):
          - Flag and drop any intel_live report contradicted by hard KB facts.
          - Override mine_belief with exact KB posteriors (0.0 safe, 1.0 mine).
          - Zero out eliminated file_belief cells and renormalize.
        Returns newly contradicted reports detected on this update.
        """
        safe_set = set(proven_safe)
        mine_set = set(proven_mines)
        cand_set = set(file_candidates)
        newly_contradicted: List[ScoredReport] = []

        recompute_priors = False
        for rep in self.reports:
            if rep.status == "CONTRADICTED":
                continue
            contradicted = False
            consistent = False
            if rep.claim == "MINE":
                if rep.cell in safe_set:
                    contradicted = True
                elif rep.cell in mine_set:
                    consistent = True
            elif rep.claim == "CLEAR":
                if rep.cell in mine_set:
                    contradicted = True
                elif rep.cell in safe_set:
                    consistent = True
            elif rep.claim == "FILE":
                if rep.cell not in cand_set:
                    contradicted = True
                elif len(cand_set) == 1 and rep.cell in cand_set:
                    consistent = True

            if contradicted:
                rep.status = "CONTRADICTED"
                newly_contradicted.append(rep)
                recompute_priors = True
            elif consistent:
                rep.status = "CONSISTENT"

        if recompute_priors:
            self._compute_priors()

        # Hard sensor/logic overrides
        for c in ALL_CELLS:
            if c in safe_set:
                self.mine_belief[c] = 0.0
            elif c in mine_set:
                self.mine_belief[c] = 1.0
            else:
                self.mine_belief[c] = float(mine_posteriors.get(c, self.mine_prior[c]))

        # File belief strictly restricted to surviving KB file_candidates
        f_raw = {c: (self.file_prior[c] if c in cand_set else 0.0) for c in ALL_CELLS}
        f_tot = sum(f_raw.values())
        if f_tot > 0:
            self.file_belief = {c: v / f_tot for c, v in f_raw.items()}
        elif cand_set:
            u = 1.0 / len(cand_set)
            self.file_belief = {c: (u if c in cand_set else 0.0) for c in ALL_CELLS}
        else:
            self.file_belief = {c: 0.0 for c in ALL_CELLS}

        return newly_contradicted


if __name__ == "__main__":
    import json
    from intel_ml import DEFAULT_MODEL_PATH as _DMP, train_and_evaluate_models as _train_eval

    base = os.path.dirname(os.path.abspath(__file__))
    summary = _train_eval(
        os.path.join(base, "data", "intel_history.csv"),
        os.path.join(base, "data", "ping_calibration.csv"),
        save_path=_DMP,
        generate_plots_dir=os.path.join(base, "plots"),
    )
    printable = {
        k: v
        for k, v in summary.items()
        if k not in ("clf_model", "reg_model")
    }
    print(json.dumps(printable, indent=2))
