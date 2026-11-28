"""
Spatial Clustering (DBSCAN + GMM on sigint_pings.csv) and Signal Strength
Regression + Grid-Likelihood Trilateration (`ml/spatial.py`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import DBSCAN
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from sim import SIZE

Cell = Tuple[int, int]
ALL_CELLS: Tuple[Cell, ...] = tuple(
    (r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)
)


def evaluate_and_fit_regression(ping_cal_path: str) -> Dict[str, Any]:
    """Compare Linear, Ridge, and Poly2+Ridge on ping_calibration.csv via 5-Fold CV."""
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
        "GradientBoostingReg": GradientBoostingRegressor(
            n_estimators=80, learning_rate=0.06, max_depth=3, random_state=42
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

    return {
        "best_reg_name": best_reg_name,
        "reg_model": best_reg,
        "reg_results": reg_results,
        "reg_resid_std": best_reg_resid_std,
        "reg_oof": reg_oof_store[best_reg_name],
        "cal_df": pc,
    }


def cluster_sigint_pings(sigint_path: str) -> Dict[str, Any]:
    """
    Cluster (x=col, y=row) intercepted SIGINT transmissions using DBSCAN
    (silhouette-tuned eps) + GMM (BIC-selected) and snap density to the 8x8 grid.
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
            "n_noise": 0,
        }

    coords = df[["x", "y"]].values.astype(float)

    best_eps = 1.1
    best_score = -2.0
    best_labels = np.full(len(coords), -1)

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
            frac_in = float(np.mean(mask))
            sc = 0.25 * frac_in
            if sc > best_score:
                best_score = sc
                best_eps = eps
                best_labels = lbls

    best_gmm: Optional[GaussianMixture] = None
    best_bic = float("inf")
    max_k = min(4, len(coords))
    for k in range(1, max_k + 1):
        gmm = GaussianMixture(
            n_components=k, covariance_type="full", reg_covar=0.15, random_state=42
        )
        gmm.fit(coords)
        bic = float(gmm.bic(coords))
        if bic < best_bic:
            best_bic = bic
            best_gmm = gmm

    core_points = coords[best_labels != -1] if np.any(best_labels != -1) else coords
    centroids: List[Tuple[float, float, int]] = []
    for cid in sorted(set(best_labels)):
        if cid == -1:
            continue
        pts = coords[best_labels == cid]
        centroids.append((float(pts[:, 0].mean()), float(pts[:, 1].mean()), int(len(pts))))

    sigma_ping = 0.75
    grid_arr = np.array([[float(c), float(r)] for (r, c) in ALL_CELLS])
    gmm_logp = best_gmm.score_samples(grid_arr) if best_gmm is not None else np.zeros(len(ALL_CELLS))
    gmm_p = np.exp(gmm_logp - np.max(gmm_logp))

    grid_scores: Dict[Cell, float] = {}
    for idx, cell in enumerate(ALL_CELLS):
        r, c = cell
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
    Predict d_hat_i from each listening post and compute weighted Gaussian
    grid-likelihood trilateration over the 8x8 grid.
    """
    lp = pd.read_csv(listening_posts_path)
    if lp.empty:
        uniform = {c: 1.0 / len(ALL_CELLS) for c in ALL_CELLS}
        return {"grid_probs": uniform, "pred_distances": [], "posts": []}

    X_lp = lp[["strength_dbm", "foliage"]]
    d_hats = np.maximum(0.2, reg_model.predict(X_lp))
    base_sigma = max(0.35, float(resid_std))

    rows = lp["row"].values.astype(float)
    cols = lp["col"].values.astype(float)
    foliages = np.clip(lp["foliage"].values.astype(float), 0.0, 1.0)
    # Foliage-weighted heteroscedastic noise: clear line-of-sight posts get tighter precision
    sigmas = base_sigma * (0.75 + 0.65 * foliages)

    log_liks: Dict[Cell, float] = {}
    max_ll = -float("inf")
    for cell in ALL_CELLS:
        r, c = cell
        dists = np.hypot(r - rows, c - cols)
        ll = -float(np.sum(((dists - d_hats) ** 2) / (2.0 * sigmas ** 2)))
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
