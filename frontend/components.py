"""
Backend helpers for the Operation DEAD DROP verification frontend (`frontend/components.py`).

Handles:
  - Running `DeadDropAgent` step-by-step on Map A, Map B, or uploaded custom map/CSV files
  - Validating uploaded map JSON and CSV schemas (`intel_live.csv`, `sigint_pings.csv`, `listening_posts.csv`)
  - Formatting grid states, belief heatmaps, scored intel reports, and ML benchmark metrics
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from typing import Any, Dict, Optional

import joblib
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
