"""
End-to-End ML Training, Cross-Validation, Plot Generation & Report Builder (`ml/train_eval.py`).
Run: python -m ml.train_eval
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from ml.classifier import DEFAULT_MODEL_PATH, evaluate_and_fit_classifier
from ml.spatial import (
    SIZE,
    cluster_sigint_pings,
    evaluate_and_fit_regression,
    trilaterate_listening_posts,
)


def generate_ml_plots(
    out_dir: str,
    clf_info: Dict[str, Any],
    reg_info: Dict[str, Any],
    base_dir: str = ROOT_DIR,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    y_true = clf_info["y_true"]
    oof_store = clf_info["oof_store"]
    best_name = clf_info["best_clf_name"]
    thresh_info = clf_info["thresh_info"]
    best_oof = oof_store[best_name]

    # Figure 1: ROC Curves, Confusion Matrix & Cost Threshold Sweep
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=140)

    ax = axes[0]
    for name, probs in oof_store.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc = roc_auc_score(y_true, probs)
        ax.plot(
            fpr,
            tpr,
            linewidth=2.4 if name == best_name else 1.3,
            linestyle="-" if name == best_name else "--",
            label=f"{name} ({auc:.3f})",
        )
    ax.plot([0, 1], [0, 1], "k:", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("5-Fold OOF ROC Curves")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25)

    ax = axes[1]
    tau_opt = thresh_info["empirical_tau"]
    cm = confusion_matrix(y_true, (best_oof >= tau_opt).astype(int))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred False (0)", "Pred True (1)"])
    ax.set_yticklabels(["Actual False (0)", "Actual True (1)"])
    ax.set_title(f"{best_name} CM (tau*={tau_opt:.2f})")
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    ax = axes[2]
    ax.plot(thresh_info["sweep_taus"], thresh_info["sweep_costs"], color="#1f77b4", linewidth=2.0, label="Expected Cost")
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

    # Figure 2: Signal Regression + Practice Map Spatial Fusion
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=140)
    pc = reg_info["cal_df"]
    reg_oof = reg_info["reg_oof"]
    best_reg_name = reg_info["best_reg_name"]

    ax = axes[0]
    ax.scatter(pc["distance"], reg_oof, alpha=0.65, s=22, color="#1f77b4", edgecolors="none")
    lims = [0, max(pc["distance"].max(), reg_oof.max()) + 0.5]
    ax.plot(lims, lims, "r--", linewidth=1.4, label="Ideal y=x")
    rmse = float(np.sqrt(np.mean((pc["distance"].values - reg_oof) ** 2)))
    ax.set_xlabel("True Distance (cells)")
    ax.set_ylabel("OOF Predicted Distance")
    ax.set_title(f"{best_reg_name} (RMSE={rmse:.3f})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    for idx, mname in enumerate(["map_A", "map_B"], start=1):
        ax = axes[idx]
        pings_path = os.path.join(base_dir, "maps", mname, "sigint_pings.csv")
        lp_path = os.path.join(base_dir, "maps", mname, "listening_posts.csv")
        if os.path.exists(pings_path) and os.path.exists(lp_path):
            pings = pd.read_csv(pings_path)
            lp = pd.read_csv(lp_path)
            sig_res = cluster_sigint_pings(pings_path)
            trilat = trilaterate_listening_posts(
                lp_path, reg_info["reg_model"], reg_info["reg_resid_std"]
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


def run_training_pipeline(
    intel_history_path: Optional[str] = None,
    ping_cal_path: Optional[str] = None,
    save_path: str = DEFAULT_MODEL_PATH,
    plots_dir: Optional[str] = None,
) -> Dict[str, Any]:
    ih_path = intel_history_path or os.path.join(ROOT_DIR, "data", "intel_history.csv")
    pc_path = ping_cal_path or os.path.join(ROOT_DIR, "data", "ping_calibration.csv")
    p_dir = plots_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")

    clf_info = evaluate_and_fit_classifier(ih_path)
    reg_info = evaluate_and_fit_regression(pc_path)

    bundle = {
        "best_clf_name": clf_info["best_clf_name"],
        "clf_model": clf_info["clf_model"],
        "clf_results": clf_info["clf_results"],
        "thresh_info": clf_info["thresh_info"],
        "slice_metrics": clf_info["slice_metrics"],
        "best_reg_name": reg_info["best_reg_name"],
        "reg_model": reg_info["reg_model"],
        "reg_results": reg_info["reg_results"],
        "reg_resid_std": reg_info["reg_resid_std"],
    }
    if save_path:
        joblib.dump(bundle, save_path)

    generate_ml_plots(p_dir, clf_info, reg_info, base_dir=ROOT_DIR)
    return bundle


if __name__ == "__main__":
    summary = run_training_pipeline()
    printable = {k: v for k, v in summary.items() if k not in ("clf_model", "reg_model")}
    print(json.dumps(printable, indent=2))
