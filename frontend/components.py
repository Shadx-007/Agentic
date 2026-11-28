"""
Backend helpers for the Operation DEAD DROP verification frontend (`frontend/components.py`).

Handles:
  - Running `DeadDropAgent` step-by-step on Map A, Map B, or uploaded custom map/CSV files
  - Validating uploaded map JSON and CSV schemas (`intel_live.csv`, `sigint_pings.csv`, `listening_posts.csv`)
  - Formatting grid states, belief heatmaps, scored intel reports, and ML benchmark metrics
"""

from __future__ import annotations

import io
import json
import math
import os
import random
import shutil
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from agent import DeadDropAgent
from ml.classifier import DEFAULT_MODEL_PATH
from sim import SIZE, Sim

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _snapshot_step(
    step_idx: int,
    percept: dict,
    action_str: str,
    mode_str: str,
    sim: Sim,
    ag: DeadDropAgent,
    res: Any,
) -> Dict[str, Any]:
    return {
        "step": step_idx,
        "pos": list(percept["pos"]),
        "tremor": bool(percept["tremor"]),
        "signal": str(percept["signal"]),
        "has_file": bool(percept["has_file"]),
        "actions_left": int(percept["actions_left"]),
        "last_result": str(percept["last_result"]),
        "action": action_str,
        "mode": mode_str,
        "visited": [list(c) for c in sim._visited],
        "proven_safe": [list(c) for c in res.proven_safe],
        "proven_mines": [list(c) for c in res.proven_mines],
        "file_candidates": [list(c) for c in res.file_candidates],
        "mine_belief": {
            f"{r},{c}": round(float(ag.belief_map.mine_belief[(r, c)]), 4)
            for r in range(1, SIZE + 1)
            for c in range(1, SIZE + 1)
        },
        "file_belief": {
            f"{r},{c}": round(float(ag.belief_map.file_belief[(r, c)]), 4)
            for r in range(1, SIZE + 1)
            for c in range(1, SIZE + 1)
        },
    }


def execute_sim_with_telemetry(sim: Sim) -> Dict[str, Any]:
    """Run DeadDropAgent on `sim` and capture full per-step telemetry for the UI."""
    t0 = time.perf_counter()
    percept = sim.reset()
    ag = DeadDropAgent(sim)

    init_res = ag.prop_kb.infer(mine_priors=ag.belief_map.mine_prior)
    ag.belief_map.update_from_kb(
        init_res.proven_safe,
        init_res.proven_mines,
        init_res.file_candidates,
        init_res.mine_posteriors,
    )
    steps = [_snapshot_step(0, percept, "START", "INIT", sim, ag, init_res)]

    while not percept["mission_over"]:
        action = ag.step_and_decide(percept)
        percept = sim.step(action)
        res = ag.prop_kb.infer(mine_priors=ag.belief_map.mine_prior)
        ag.belief_map.update_from_kb(
            res.proven_safe,
            res.proven_mines,
            res.file_candidates,
            res.mine_posteriors,
        )
        mode_str = "EXTRACT" if action[0] == "EXTRACT" else "MOVE"
        steps.append(
            _snapshot_step(
                len(steps),
                percept,
                " ".join(str(x) for x in action),
                mode_str,
                sim,
                ag,
                res,
            )
        )

    elapsed_s = round(time.perf_counter() - t0, 3)
    reports_out = [
        {
            "report_id": r.report_id,
            "cell": list(r.cell),
            "claim": r.claim,
            "source": r.source,
            "p_accurate": round(r.p_accurate, 4),
            "accepted": r.accepted,
            "status": r.status,
        }
        for r in ag.belief_map.reports
    ]
    top_trilat = [
        {"cell": list(c), "prob": round(float(p), 4)}
        for c, p in sorted(
            ag.belief_map.trilat_info["grid_probs"].items(),
            key=lambda kv: kv[1],
            reverse=True,
        )[:5]
    ]
    sig = ag.belief_map.sigint_info
    return {
        "summary": sim.summary(),
        "elapsed_s": elapsed_s,
        "mines": [list(m) for m in sorted(sim._mines)],
        "file": list(sim._file),
        "steps": steps,
        "trace": "\n".join(ag.trace_lines),
        "reports": reports_out,
        "sigint": {
            "best_eps": sig.get("best_eps"),
            "n_clusters": sig.get("n_clusters"),
            "n_noise": sig.get("n_noise"),
            "centroids": sig.get("centroids", []),
        },
        "top_trilat": top_trilat,
    }


def run_practice_map(map_name: str) -> Dict[str, Any]:
    sim = Sim.practice(map_name, kit_dir=ROOT_DIR)
    return execute_sim_with_telemetry(sim)


def generate_synthetic_intel_for_map(
    mines: List[List[int]],
    file_pos: List[int],
    seed: Optional[int] = None,
) -> Tuple[bytes, bytes, bytes]:
    """
    Generate realistic pre-mission intel_live.csv, sigint_pings.csv, and
    listening_posts.csv matched to a user-built or random custom map, including
    both accurate reports/clusters and realistic noise/decoy reports so the
    ML classifier, DBSCAN, trilateration, and Rule 1 (Sensors Beat Intel)
    are genuinely exercised.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    mine_set = {tuple(m) for m in mines}
    f_r, f_c = int(file_pos[0]), int(file_pos[1])
    safe_cells = [
        (r, c)
        for r in range(1, SIZE + 1)
        for c in range(1, SIZE + 1)
        if (r, c) not in mine_set and (r, c) != (f_r, f_c) and (r, c) not in ((1, 1), (1, 2), (2, 1))
    ]

    # 1. listening_posts.csv calibrated from data/ping_calibration.csv physics
    cal_path = os.path.join(ROOT_DIR, "data", "ping_calibration.csv")
    cal_df = pd.read_csv(cal_path)
    # Fit strength_dbm ~ a * distance + b * foliage + c
    A = np.column_stack([cal_df["distance"].values, cal_df["foliage"].values, np.ones(len(cal_df))])
    coef, _, _, _ = np.linalg.lstsq(A, cal_df["strength_dbm"].values, rcond=None)

    post_candidates = [
        (r, c)
        for r in range(2, SIZE)
        for c in range(2, SIZE)
        if (r, c) != (f_r, f_c)
    ]
    chosen_posts = rng.sample(post_candidates, min(5, len(post_candidates)))
    lp_rows = []
    for i, (pr, pc) in enumerate(chosen_posts, start=1):
        d = math.hypot(pr - f_r, pc - f_c)
        fol = round(rng.uniform(0.10, 0.95), 2)
        dbm = float(coef[0] * d + coef[1] * fol + coef[2] + np_rng.normal(0.0, 2.2))
        lp_rows.append(
            {
                "post_id": f"L{i}",
                "row": pr,
                "col": pc,
                "foliage": fol,
                "strength_dbm": round(dbm, 1),
            }
        )
    lp_bytes = pd.DataFrame(lp_rows).to_csv(index=False).encode("utf-8")

    # 2. sigint_pings.csv: main cluster near (x=f_c, y=f_r) + small decoy + noise
    sig_rows = []
    decoy_r, decoy_c = rng.choice(safe_cells) if safe_cells else (4, 4)
    for i in range(1, 43):
        u = rng.random()
        if u < 0.68:
            x = float(np.clip(f_c + np_rng.normal(0.0, 0.65), 0.5, 8.5))
            y = float(np.clip(f_r + np_rng.normal(0.0, 0.65), 0.5, 8.5))
        elif u < 0.84:
            x = float(np.clip(decoy_c + np_rng.normal(0.0, 0.55), 0.5, 8.5))
            y = float(np.clip(decoy_r + np_rng.normal(0.0, 0.55), 0.5, 8.5))
        else:
            x = round(rng.uniform(0.5, 8.5), 2)
            y = round(rng.uniform(0.5, 8.5), 2)
        sig_rows.append({"ping_id": f"P{i:02d}", "x": round(x, 2), "y": round(y, 2)})
    sig_bytes = pd.DataFrame(sig_rows).to_csv(index=False).encode("utf-8")

    # 3. intel_live.csv: 14 mixed reliable & unreliable reports
    sources = ["DRONE", "SATELLITE", "SIGINT", "INFORMANT"]
    intel_rows = []
    # 2 file reports (1 high quality true, 1 noisy/stale decoy)
    intel_rows.append(
        {
            "report_id": "R01",
            "row": f_r,
            "col": f_c,
            "claim": "FILE",
            "source": "DRONE",
            "age_hrs": round(rng.uniform(1.5, 10.0), 1),
            "corroborations": rng.randint(3, 5),
            "signal": round(rng.uniform(0.70, 0.92), 2),
        }
    )
    fake_file = rng.choice(safe_cells) if safe_cells else (2, 7)
    intel_rows.append(
        {
            "report_id": "R02",
            "row": fake_file[0],
            "col": fake_file[1],
            "claim": "FILE",
            "source": "INFORMANT",
            "age_hrs": round(rng.uniform(28.0, 46.0), 1),
            "corroborations": 0,
            "signal": round(rng.uniform(0.15, 0.40), 2),
        }
    )
    # True mine reports + false mine/clear reports
    idx = 3
    for mr, mc in sorted(mine_set):
        intel_rows.append(
            {
                "report_id": f"R{idx:02d}",
                "row": mr,
                "col": mc,
                "claim": "MINE",
                "source": rng.choice(["DRONE", "SATELLITE", "SIGINT"]),
                "age_hrs": round(rng.uniform(1.0, 14.0), 1),
                "corroborations": rng.randint(2, 4),
                "signal": round(rng.uniform(0.62, 0.90), 2),
            }
        )
        idx += 1
    while idx <= 14:
        cell = rng.choice(safe_cells) if safe_cells else (4, 4)
        is_false_mine = rng.random() < 0.45
        claim = "MINE" if is_false_mine else "CLEAR"
        intel_rows.append(
            {
                "report_id": f"R{idx:02d}",
                "row": cell[0],
                "col": cell[1],
                "claim": claim,
                "source": rng.choice(sources),
                "age_hrs": round(rng.uniform(12.0, 44.0) if is_false_mine else rng.uniform(2.0, 20.0), 1),
                "corroborations": rng.randint(0, 1) if is_false_mine else rng.randint(2, 4),
                "signal": round(rng.uniform(0.12, 0.48) if is_false_mine else rng.uniform(0.55, 0.88), 2),
            }
        )
        idx += 1

    intel_bytes = pd.DataFrame(intel_rows).to_csv(index=False).encode("utf-8")
    return intel_bytes, sig_bytes, lp_bytes


def run_uploaded_mission(
    base_map: str,
    map_json_bytes: Optional[bytes] = None,
    intel_live_bytes: Optional[bytes] = None,
    sigint_pings_bytes: Optional[bytes] = None,
    listening_posts_bytes: Optional[bytes] = None,
) -> Dict[str, Any]:
    """
    Create an isolated temporary scenario directory combining user-uploaded
    files with fallback defaults from `base_map`, validate schemas, and run `agent`.
    """
    if base_map not in ("map_A", "map_B"):
        base_map = "map_A"

    tmp_dir = tempfile.mkdtemp(prefix="dead_drop_upload_")
    try:
        map_dir = os.path.join(tmp_dir, "custom_map")
        os.makedirs(map_dir, exist_ok=True)
        map_json_path = os.path.join(tmp_dir, "custom_map.json")

        # 1. Map JSON
        if map_json_bytes:
            parsed = json.loads(map_json_bytes.decode("utf-8"))
            if "mines" not in parsed or "file" not in parsed:
                raise ValueError("Uploaded map JSON must contain 'mines' and 'file' keys.")
            with open(map_json_path, "w", encoding="utf-8") as f:
                json.dump(parsed, f)
        else:
            shutil.copy(
                os.path.join(ROOT_DIR, "maps", f"{base_map}.json"), map_json_path
            )

        # 2. Required per-map CSVs (uploaded or fallback to base_map)
        csv_specs = [
            ("intel_live.csv", intel_live_bytes, {"row", "col", "claim", "source", "age_hrs", "corroborations", "signal"}),
            ("sigint_pings.csv", sigint_pings_bytes, {"x", "y"}),
            ("listening_posts.csv", listening_posts_bytes, {"row", "col", "foliage", "strength_dbm"}),
        ]
        for fname, raw_bytes, req_cols in csv_specs:
            dst = os.path.join(map_dir, fname)
            if raw_bytes:
                with open(dst, "wb") as f:
                    f.write(raw_bytes)
                df = pd.read_csv(dst)
                missing = req_cols - set(df.columns)
                if missing:
                    raise ValueError(f"{fname} is missing required columns: {sorted(missing)}")
            else:
                shutil.copy(os.path.join(ROOT_DIR, "maps", base_map, fname), dst)

        sim = Sim(map_json_path, map_dir, os.path.join(ROOT_DIR, "data"))
        sim.name = "custom_upload"
        return execute_sim_with_telemetry(sim)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def get_ml_summary() -> Dict[str, Any]:
    """Load persisted ML evaluation metrics for display in the frontend."""
    if not os.path.exists(DEFAULT_MODEL_PATH):
        from ml.train_eval import run_training_pipeline

        bundle = run_training_pipeline()
    else:
        bundle = joblib.load(DEFAULT_MODEL_PATH)

    return {
        "best_clf_name": bundle.get("best_clf_name"),
        "clf_results": bundle.get("clf_results", {}),
        "thresh_info": {
            k: v
            for k, v in bundle.get("thresh_info", {}).items()
            if k not in ("sweep_taus", "sweep_costs")
        },
        "slice_metrics": bundle.get("slice_metrics", {}),
        "best_reg_name": bundle.get("best_reg_name"),
        "reg_results": bundle.get("reg_results", {}),
        "reg_resid_std": bundle.get("reg_resid_std"),
    }


_DARK_PLOT_CACHE: Dict[str, bytes] = {}
_ML_EVAL_CACHE: Dict[str, Any] = {}


def _get_ml_eval_cache() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if "clf_info" not in _ML_EVAL_CACHE or "reg_info" not in _ML_EVAL_CACHE:
        from ml.classifier import evaluate_and_fit_classifier
        from ml.spatial import evaluate_and_fit_regression

        ih_path = os.path.join(ROOT_DIR, "data", "intel_history.csv")
        pc_path = os.path.join(ROOT_DIR, "data", "ping_calibration.csv")
        _ML_EVAL_CACHE["clf_info"] = evaluate_and_fit_classifier(ih_path)
        _ML_EVAL_CACHE["reg_info"] = evaluate_and_fit_regression(pc_path)
    return _ML_EVAL_CACHE["clf_info"], _ML_EVAL_CACHE["reg_info"]


def render_dark_ml_plot(plot_name: str) -> bytes:
    """
    Render clean dark-themed (#131822) Matplotlib PNG charts using the
    tactical palette (#E5B84B, #38BDF8, #22C55E, #EF4444) without touching `ml/`.
    """
    if plot_name in _DARK_PLOT_CACHE:
        return _DARK_PLOT_CACHE[plot_name]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
    from ml.spatial import cluster_sigint_pings, trilaterate_listening_posts

    clf_info, reg_info = _get_ml_eval_cache()

    BG = "#131822"
    AX_BG = "#0B0E14"
    BORDER = "#232B3A"
    TXT = "#E2E8F0"
    MUTED = "#94A3B8"
    GOLD = "#E5B84B"
    INFO = "#38BDF8"
    SAFE = "#22C55E"
    DANGER = "#EF4444"
    PURPLE = "#A78BFA"

    def style_ax(ax: Any, title: str) -> None:
        ax.set_facecolor(AX_BG)
        for spine in ax.spines.values():
            spine.set_color(BORDER)
            spine.set_linewidth(1.0)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.set_title(title, color=TXT, fontsize=10.5, fontweight="bold", pad=10)
        ax.grid(color=BORDER, alpha=0.5, linewidth=0.7)

    buf = io.BytesIO()

    if plot_name == "roc":
        y_true = clf_info["y_true"]
        oof_store = clf_info["oof_store"]
        best_name = clf_info["best_clf_name"]
        palette = [GOLD, INFO, SAFE, PURPLE, DANGER]

        fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=150, facecolor=BG)
        for idx, (name, probs) in enumerate(oof_store.items()):
            fpr, tpr, _ = roc_curve(y_true, probs)
            auc = roc_auc_score(y_true, probs)
            is_best = name == best_name
            ax.plot(
                fpr,
                tpr,
                color=palette[idx % len(palette)],
                linewidth=2.5 if is_best else 1.4,
                linestyle="-" if is_best else "--",
                alpha=1.0 if is_best else 0.8,
                label=f"{name} ({auc:.3f})",
            )
        ax.plot([0, 1], [0, 1], color="#475569", linestyle=":", linewidth=1.1)
        ax.set_xlabel("False Positive Rate", fontsize=9)
        ax.set_ylabel("True Positive Rate", fontsize=9)
        style_ax(ax, "5-Fold OOF ROC Curves (intel_history.csv)")
        leg = ax.legend(fontsize=8, loc="lower right", facecolor=BG, edgecolor=BORDER, labelcolor=TXT)
        leg.get_frame().set_alpha(0.92)
        fig.tight_layout()
        fig.savefig(buf, format="png", facecolor=BG)
        plt.close(fig)

    elif plot_name == "cost_cm":
        y_true = clf_info["y_true"]
        best_name = clf_info["best_clf_name"]
        best_oof = clf_info["oof_store"][best_name]
        thresh_info = clf_info["thresh_info"]
        tau_opt = thresh_info["empirical_tau"]

        fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.8), dpi=150, facecolor=BG)

        # Confusion matrix
        ax0 = axes[0]
        cm = confusion_matrix(y_true, (best_oof >= tau_opt).astype(int))
        cmap = LinearSegmentedColormap.from_list("tac", ["#0B0E14", "#1E3A5F", INFO])
        ax0.imshow(cm, cmap=cmap)
        ax0.set_xticks([0, 1])
        ax0.set_yticks([0, 1])
        ax0.set_xticklabels(["Pred 0", "Pred 1"])
        ax0.set_yticklabels(["True 0", "True 1"])
        style_ax(ax0, f"Confusion Matrix (τ*={tau_opt:.2f})")
        ax0.grid(False)
        for i in range(2):
            for j in range(2):
                c_txt = "#0B0E14" if cm[i, j] > cm.max() * 0.65 else TXT
                ax0.text(j, i, str(cm[i, j]), ha="center", va="center", color=c_txt, fontsize=12, fontweight="bold")

        # Cost threshold sweep
        ax1 = axes[1]
        ax1.plot(thresh_info["sweep_taus"], thresh_info["sweep_costs"], color=INFO, linewidth=2.2, label="Expected Cost")
        ax1.axvline(tau_opt, color=DANGER, linestyle="--", linewidth=1.6, label=f"Emp τ*={tau_opt:.2f}")
        ax1.axvline(thresh_info["analytical_tau"], color=SAFE, linestyle=":", linewidth=1.6, label=f"Analyt τ*={thresh_info['analytical_tau']:.2f}")
        ax1.axvline(0.5, color=GOLD, linestyle="-.", alpha=0.8, linewidth=1.2, label="Naive 0.50")
        ax1.set_xlabel("Threshold (τ)", fontsize=9)
        ax1.set_ylabel("Expected Cost", fontsize=9)
        style_ax(ax1, "Asymmetric Cost Sweep")
        leg = ax1.legend(fontsize=7.5, loc="upper right", facecolor=BG, edgecolor=BORDER, labelcolor=TXT)
        leg.get_frame().set_alpha(0.92)

        fig.tight_layout()
        fig.savefig(buf, format="png", facecolor=BG)
        plt.close(fig)

    elif plot_name == "regression":
        pc = reg_info["cal_df"]
        reg_oof = reg_info["reg_oof"]
        best_reg_name = reg_info["best_reg_name"]

        fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=150, facecolor=BG)
        ax.scatter(pc["distance"], reg_oof, alpha=0.75, s=26, color=INFO, edgecolors="#0B0E14", linewidths=0.4, label="OOF Predictions")
        lims = [0, max(pc["distance"].max(), reg_oof.max()) + 0.5]
        ax.plot(lims, lims, color=GOLD, linestyle="--", linewidth=1.6, label="Ideal y = x")
        rmse = float(np.sqrt(np.mean((pc["distance"].values - reg_oof) ** 2)))
        ax.set_xlabel("True Distance (cells)", fontsize=9)
        ax.set_ylabel("OOF Predicted Distance", fontsize=9)
        style_ax(ax, f"Calibration Regression: {best_reg_name} (RMSE={rmse:.3f})")
        leg = ax.legend(fontsize=8, loc="upper left", facecolor=BG, edgecolor=BORDER, labelcolor=TXT)
        leg.get_frame().set_alpha(0.92)
        fig.tight_layout()
        fig.savefig(buf, format="png", facecolor=BG)
        plt.close(fig)

    elif plot_name == "spatial":
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.8), dpi=150, facecolor=BG)
        heat_cmap = LinearSegmentedColormap.from_list("tac_heat", ["#0B0E14", "#1E293B", GOLD, DANGER])

        for idx, mname in enumerate(["map_A", "map_B"]):
            ax = axes[idx]
            pings_path = os.path.join(ROOT_DIR, "maps", mname, "sigint_pings.csv")
            lp_path = os.path.join(ROOT_DIR, "maps", mname, "listening_posts.csv")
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
                ax.imshow(grid_p, origin="lower", extent=[0.5, 8.5, 0.5, 8.5], cmap=heat_cmap, alpha=0.9)
                labels = sig_res["labels"]
                noise_mask = labels == -1
                ax.scatter(pings.loc[noise_mask, "x"], pings.loc[noise_mask, "y"], c=MUTED, s=16, marker="x", label="Noise")
                ax.scatter(pings.loc[~noise_mask, "x"], pings.loc[~noise_mask, "y"], c=INFO, edgecolors="#0B0E14", s=24, label="Cluster")
                ax.scatter(lp["col"], lp["row"], c=SAFE, marker="^", s=55, edgecolors="#0B0E14", label="Posts")
                ax.set_xlim(0.5, 8.5)
                ax.set_ylim(0.5, 8.5)
                ax.set_xticks(range(1, 9))
                ax.set_yticks(range(1, 9))
                ax.set_xlabel("Col (x)", fontsize=8.5)
                ax.set_ylabel("Row (y)", fontsize=8.5)
                style_ax(ax, f"{mname}: Spatial Fusion")
                ax.grid(color=BORDER, alpha=0.35, linewidth=0.6)
                leg = ax.legend(fontsize=7, loc="upper right", facecolor=BG, edgecolor=BORDER, labelcolor=TXT)
                leg.get_frame().set_alpha(0.88)

        fig.tight_layout()
        fig.savefig(buf, format="png", facecolor=BG)
        plt.close(fig)
    else:
        raise ValueError(f"Unknown plot name: {plot_name}")

    data = buf.getvalue()
    _DARK_PLOT_CACHE[plot_name] = data
    return data
