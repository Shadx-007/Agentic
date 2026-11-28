"""
Bayesian 8x8 Belief Grid & Rule 1 (Sensors Beat Intel) Fusion (`ml/belief_map.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Dict, Iterable, List, Tuple

import joblib
import pandas as pd

from ml.classifier import DEFAULT_MODEL_PATH, evaluate_and_fit_classifier
from ml.spatial import (
    ALL_CELLS,
    cluster_sigint_pings,
    evaluate_and_fit_regression,
    trilaterate_listening_posts,
)
from sim import MP

Cell = Tuple[int, int]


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
    hard constraints (Rule 1: Sensors Beat Intel).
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
            clf_info = evaluate_and_fit_classifier(intel_history_path)
            reg_info = evaluate_and_fit_regression(ping_cal_path)
            bundle = {
                "clf_model": clf_info["clf_model"],
                "thresh_info": clf_info["thresh_info"],
                "reg_model": reg_info["reg_model"],
                "reg_resid_std": reg_info["reg_resid_std"],
            }

        self.clf_model = bundle["clf_model"]
        self.reg_model = bundle["reg_model"]
        self.reg_resid_std = bundle["reg_resid_std"]
        self.thresh_info = bundle["thresh_info"]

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

        self.sigint_info = cluster_sigint_pings(sigint_pings_path)
        self.trilat_info = trilaterate_listening_posts(
            listening_posts_path, self.reg_model, self.reg_resid_std
        )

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
        mine_rep_count = sum(
            1 for r in self.reports if r.status != "CONTRADICTED" and r.claim == "MINE" and r.accepted
        )
        base_mine_p = max(4.0 / 61.0, min(0.35, max(4.0, float(mine_rep_count)) / 61.0))
        base_logit = math.log(base_mine_p / (1.0 - base_mine_p))

        mine_logits: Dict[Cell, float] = {c: base_logit for c in ALL_CELLS}
        for c in ((1, 1), (1, 2), (2, 1)):
            mine_logits[c] = -30.0

        # Entropy-adaptive spatial fusion: weight sharper localization sensors higher
        def _norm_entropy(probs_dict: Dict[Cell, float]) -> float:
            h = 0.0
            for c in ALL_CELLS:
                p = max(1e-12, float(probs_dict.get(c, 0.0)))
                h -= p * math.log(p)
            return h / math.log(len(ALL_CELLS))

        h_tri = _norm_entropy(self.trilat_info["grid_probs"])
        h_sig = _norm_entropy(self.sigint_info["grid_probs"])
        prec_tri = 1.0 / max(0.08, h_tri ** 2)
        prec_sig = 1.0 / max(0.08, h_sig ** 2)
        w_tri = prec_tri / (prec_tri + prec_sig)
        w_sig = prec_sig / (prec_tri + prec_sig)

        file_scores: Dict[Cell, float] = {}
        for c in ALL_CELLS:
            if c == MP:
                file_scores[c] = 0.0
                continue
            p_trilat = self.trilat_info["grid_probs"].get(c, 1.0 / 63.0)
            p_sig = self.sigint_info["grid_probs"].get(c, 1.0 / 63.0)
            file_scores[c] = (w_tri * p_trilat + w_sig * p_sig) + 1e-5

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

            if rep.claim == "MINE":
                llr = math.log((0.15 + 0.80 * p_acc) / (0.85 - 0.80 * p_acc + 1e-6))
                mine_logits[c] += max(0.0, llr)
            elif rep.claim == "CLEAR":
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
        """Enforce Rule 1 (Sensors Beat Intel) and drop contradicted reports."""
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

        for c in ALL_CELLS:
            if c in safe_set:
                self.mine_belief[c] = 0.0
            elif c in mine_set:
                self.mine_belief[c] = 1.0
            else:
                self.mine_belief[c] = float(mine_posteriors.get(c, self.mine_prior[c]))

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
