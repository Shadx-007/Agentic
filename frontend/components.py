"""
Real-time Backend Engine for Operation DEAD DROP (`frontend/components.py`).

Maintains the active dataset session (default or user-uploaded `intel_history.csv`,
`ping_calibration.csv`, plus per-map files), keyed by SHA256 data hash so every
upload, dataset reset, map switch, or simulation step triggers fresh ML evaluation
and real-time belief telemetry with zero stale state.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import shutil
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import agent as agent_mod
from agent import DeadDropAgent
from ml.classifier import DEFAULT_MODEL_PATH, evaluate_and_fit_classifier
from ml.spatial import (
    SIZE,
    evaluate_and_fit_regression,
)
from sim import Sim

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_HISTORY_PATH = os.path.join(ROOT_DIR, "data", "intel_history.csv")
DEFAULT_CAL_PATH = os.path.join(ROOT_DIR, "data", "ping_calibration.csv")

_LOCK = threading.Lock()


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


class DatasetSession:
    """Single source of truth for active training & calibration datasets."""

    def __init__(self) -> None:
        self.reset_defaults()

    def reset_defaults(self) -> None:
        self.intel_history_bytes: bytes = _read_bytes(DEFAULT_HISTORY_PATH)
        self.ping_calibration_bytes: bytes = _read_bytes(DEFAULT_CAL_PATH)
        self.intel_history_label: str = "data/intel_history.csv"
        self.ping_calibration_label: str = "data/ping_calibration.csv"
        self.is_custom_history: bool = False
        self.is_custom_calibration: bool = False

    @property
    def data_hash(self) -> str:
        h = hashlib.sha256()
        h.update(self.intel_history_bytes)
        h.update(b"|")
        h.update(self.ping_calibration_bytes)
        return h.hexdigest()[:12]


SESSION = DatasetSession()
_ML_HASH_CACHE: Dict[str, Dict[str, Any]] = {}


def set_active_datasets(
    intel_history_bytes: Optional[bytes] = None,
    intel_history_name: Optional[str] = None,
    ping_calibration_bytes: Optional[bytes] = None,
    ping_calibration_name: Optional[str] = None,
    reset: bool = False,
) -> Dict[str, Any]:
    """Validate and activate uploaded `intel_history.csv` / `ping_calibration.csv` or reset."""
    with _LOCK:
        if reset:
            SESSION.reset_defaults()
        if intel_history_bytes:
            df = pd.read_csv(io.BytesIO(intel_history_bytes))
            req = {"row", "col", "claim", "source", "age_hrs", "corroborations", "signal", "accurate"}
            missing = req - set(df.columns)
            if missing:
                raise ValueError(f"intel_history.csv missing columns: {sorted(missing)}")
            if len(df) < 25 or df["accurate"].nunique() < 2:
                raise ValueError("intel_history.csv needs at least 25 rows and both classes (0 and 1).")
            SESSION.intel_history_bytes = intel_history_bytes
            SESSION.intel_history_label = intel_history_name or "uploaded_intel_history.csv"
            SESSION.is_custom_history = True

        if ping_calibration_bytes:
            df_cal = pd.read_csv(io.BytesIO(ping_calibration_bytes))
            req_cal = {"distance", "foliage", "strength_dbm"}
            missing_cal = req_cal - set(df_cal.columns)
            if missing_cal:
                raise ValueError(f"ping_calibration.csv missing columns: {sorted(missing_cal)}")
            if len(df_cal) < 10:
                raise ValueError("ping_calibration.csv needs at least 10 rows.")
            SESSION.ping_calibration_bytes = ping_calibration_bytes
            SESSION.ping_calibration_label = ping_calibration_name or "uploaded_ping_calibration.csv"
            SESSION.is_custom_calibration = True

    return get_ml_summary()


def _ensure_ml_cache_for_session() -> Dict[str, Any]:
    """Compute or retrieve hash-cached live ML evaluation & fitted bundle for current SESSION."""
    d_hash = SESSION.data_hash
    if d_hash in _ML_HASH_CACHE:
        return _ML_HASH_CACHE[d_hash]

    tmp_dir = tempfile.mkdtemp(prefix=f"dead_drop_ml_{d_hash}_")
    ih_path = os.path.join(tmp_dir, "intel_history.csv")
    pc_path = os.path.join(tmp_dir, "ping_calibration.csv")
    with open(ih_path, "wb") as f:
        f.write(SESSION.intel_history_bytes)
    with open(pc_path, "wb") as f:
        f.write(SESSION.ping_calibration_bytes)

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
    bundle_path = os.path.join(tmp_dir, "active_models.joblib")
    joblib.dump(bundle, bundle_path)

    y_true = clf_info["y_true"]
    roc_curves: Dict[str, Dict[str, Any]] = {}
    oof_probs_by_model: Dict[str, List[float]] = {}
    for mname, probs in clf_info["oof_store"].items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        # Downsample ROC points cleanly for crisp lightweight SVG rendering
        if len(fpr) > 120:
            idxs = np.linspace(0, len(fpr) - 1, 120, dtype=int)
            fpr = fpr[idxs]
            tpr = tpr[idxs]
        roc_curves[mname] = {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
            "auc": round(float(roc_auc_score(y_true, probs)), 4),
        }
        oof_probs_by_model[mname] = [round(float(p), 4) for p in probs]

    cal_df = reg_info["cal_df"]
    reg_oof = reg_info["reg_oof"]

    entry = {
        "data_hash": d_hash,
        "tmp_dir": tmp_dir,
        "bundle_path": bundle_path,
        "n_history": int(len(y_true)),
        "n_calibration": int(len(cal_df)),
        "intel_history_label": SESSION.intel_history_label,
        "ping_calibration_label": SESSION.ping_calibration_label,
        "is_custom_history": SESSION.is_custom_history,
        "is_custom_calibration": SESSION.is_custom_calibration,
        "best_clf_name": clf_info["best_clf_name"],
        "clf_results": clf_info["clf_results"],
        "thresh_info": clf_info["thresh_info"],
        "slice_metrics": clf_info["slice_metrics"],
        "y_true": [int(v) for v in y_true],
        "oof_probs_by_model": oof_probs_by_model,
        "roc_curves": roc_curves,
        "best_reg_name": reg_info["best_reg_name"],
        "reg_results": reg_info["reg_results"],
        "reg_resid_std": float(reg_info["reg_resid_std"]),
        "reg_points": {
            "true": [round(float(v), 3) for v in cal_df["distance"].values],
            "pred": [round(float(v), 3) for v in reg_oof],
        },
    }
    _ML_HASH_CACHE[d_hash] = entry
    return entry


def get_ml_summary() -> Dict[str, Any]:
    """Return full real-time ML evaluation payload for interactive charts & KPIs."""
    with _LOCK:
        entry = _ensure_ml_cache_for_session()
    return {
        k: v
        for k, v in entry.items()
        if k not in ("tmp_dir", "bundle_path")
    }


def _live_reports_snapshot(ag: DeadDropAgent) -> List[Dict[str, Any]]:
    out = []
    for r in ag.belief_map.reports:
        if r.status == "CONTRADICTED":
            badge = "DROPPED BY SENSOR"
        elif r.accepted:
            badge = "ACTIVE"
        else:
            badge = "LOW TRUST"
        out.append(
            {
                "report_id": r.report_id,
                "cell": list(r.cell),
                "claim": r.claim,
                "source": r.source,
                "p_accurate": round(float(r.p_accurate), 4),
                "accepted": bool(r.accepted),
                "raw_status": r.status,
                "badge": badge,
            }
        )
    return out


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
        "reports": _live_reports_snapshot(ag),
    }


def execute_sim_with_telemetry(sim: Sim) -> Dict[str, Any]:
    """Run DeadDropAgent using the active dataset/model session and capture per-step telemetry."""
    with _LOCK:
        entry = _ensure_ml_cache_for_session()
        sim._data_dir = entry["tmp_dir"]
        orig_model_path = agent_mod.DEFAULT_MODEL_PATH
        agent_mod.DEFAULT_MODEL_PATH = entry["bundle_path"]
        try:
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
        finally:
            agent_mod.DEFAULT_MODEL_PATH = orig_model_path

    # Extract raw spatial inputs from the active map for live Spatial Fusion rendering
    sig_points: List[Dict[str, Any]] = []
    pings_path = sim.map_path("sigint_pings.csv")
    sig_info = ag.belief_map.sigint_info
    if os.path.exists(pings_path):
        pdf = pd.read_csv(pings_path)
        lbls = sig_info.get("labels", [])
        for idx, row in pdf.iterrows():
            cl = int(lbls[idx]) if idx < len(lbls) else -1
            sig_points.append({"x": round(float(row["x"]), 2), "y": round(float(row["y"]), 2), "cluster": cl})

    lp_list: List[Dict[str, Any]] = []
    lp_path = sim.map_path("listening_posts.csv")
    if os.path.exists(lp_path):
        lpdf = pd.read_csv(lp_path)
        for idx, row in lpdf.iterrows():
            lp_list.append(
                {
                    "post_id": str(row.get("post_id", f"L{idx+1}")),
                    "row": int(row["row"]),
                    "col": int(row["col"]),
                    "foliage": round(float(row["foliage"]), 2),
                    "strength_dbm": round(float(row["strength_dbm"]), 1),
                }
            )

    trilat_grid = {
        f"{c[0]},{c[1]}": round(float(p), 4)
        for c, p in ag.belief_map.trilat_info["grid_probs"].items()
    }
    top_trilat = [
        {"cell": list(c), "prob": round(float(p), 4)}
        for c, p in sorted(
            ag.belief_map.trilat_info["grid_probs"].items(),
            key=lambda kv: kv[1],
            reverse=True,
        )[:5]
    ]

    return {
        "summary": sim.summary(),
        "elapsed_s": elapsed_s,
        "data_hash": entry["data_hash"],
        "dataset_info": {
            "n_history": entry["n_history"],
            "n_calibration": entry["n_calibration"],
            "intel_history_label": entry["intel_history_label"],
            "ping_calibration_label": entry["ping_calibration_label"],
            "best_clf_name": entry["best_clf_name"],
            "tau_star": entry["thresh_info"]["empirical_tau"],
        },
        "mines": [list(m) for m in sorted(sim._mines)],
        "file": list(sim._file),
        "steps": steps,
        "trace": "\n".join(ag.trace_lines),
        "reports": steps[-1]["reports"],
        "sigint": {
            "best_eps": sig_info.get("best_eps"),
            "n_clusters": sig_info.get("n_clusters"),
            "n_noise": sig_info.get("n_noise"),
            "centroids": sig_info.get("centroids", []),
            "points": sig_points,
        },
        "listening_posts": lp_list,
        "trilat_grid": trilat_grid,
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
    """Generate realistic pre-mission CSVs calibrated against the active ping_calibration data."""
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

    cal_df = pd.read_csv(io.BytesIO(SESSION.ping_calibration_bytes))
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

    sources = ["DRONE", "SATELLITE", "SIGINT", "INFORMANT"]
    intel_rows = [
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
    ]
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
    """Run mission on uploaded/custom map JSON & CSVs against active training datasets."""
    if base_map not in ("map_A", "map_B"):
        base_map = "map_A"

    tmp_dir = tempfile.mkdtemp(prefix="dead_drop_upload_")
    try:
        map_dir = os.path.join(tmp_dir, "custom_map")
        os.makedirs(map_dir, exist_ok=True)
        map_json_path = os.path.join(tmp_dir, "custom_map.json")

        if map_json_bytes:
            parsed = json.loads(map_json_bytes.decode("utf-8"))
            if "mines" not in parsed or "file" not in parsed:
                raise ValueError("Uploaded map JSON must contain 'mines' and 'file' keys.")
            with open(map_json_path, "w", encoding="utf-8") as f:
                json.dump(parsed, f)
        else:
            shutil.copy(os.path.join(ROOT_DIR, "maps", f"{base_map}.json"), map_json_path)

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
