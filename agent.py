"""
Autonomous Agent Entry Point for Operation DEAD DROP (`agent.py`).

Keeps the exact `run(sim)` signature required by the automated scorer and
`run_practice.py`, orchestrating:
  - `ai.kb_propositional`: Level 1 Propositional KB + DPLL + resolution prover
  - `ai.kb_fol`: Level 2 FOL Horn-clause KB + unification + forward/backward chaining
  - `ai.planner`: BFS safe routing, info-gain exploration & risk-aware fallback
  - `ml.belief_map`: Calibrated intel classifier + SIGINT clustering + listening-post
    trilateration fused under Rule 1 (Sensors Beat Intel)
"""

from __future__ import annotations

import os
from typing import List, Optional, Set, Tuple

from ai.kb_fol import Atom, FOLKnowledgeBase, ResolutionProofGenerator
from ai.kb_propositional import PropositionalKB
from ai.planner import MissionPlanner
from ml.belief_map import BayesianBeliefMap
from ml.classifier import DEFAULT_MODEL_PATH

Cell = Tuple[int, int]
Action = Tuple[str, ...]


class DeadDropAgent:
    """Hybrid Logic + Probabilistic/ML Autonomous Agent."""

    def __init__(self, sim, trace_lines: Optional[List[str]] = None) -> None:
        self.sim = sim
        if getattr(sim, "unrestricted_mines", False):
            self.prop_kb = PropositionalKB(min_mines=0, max_mines=64, auto_relax=True)
        else:
            self.prop_kb = PropositionalKB()
        self.fol_kb = FOLKnowledgeBase()
        self.trace_lines: List[str] = trace_lines if trace_lines is not None else []
        self.last_prop_res = None

        self.belief_map = BayesianBeliefMap(
            intel_history_path=sim.data_path("intel_history.csv"),
            ping_cal_path=sim.data_path("ping_calibration.csv"),
            intel_live_path=sim.map_path("intel_live.csv"),
            sigint_pings_path=sim.map_path("sigint_pings.csv"),
            listening_posts_path=sim.map_path("listening_posts.csv"),
            model_path=DEFAULT_MODEL_PATH,
        )

        self.step_num = 0
        self.prev_proven_mines: Set[Cell] = set()
        self.prev_proven_file: Optional[Cell] = None

        self._log_premission()

    def _log(self, msg: str) -> None:
        self.trace_lines.append(msg)

    def _log_premission(self) -> None:
        self._log("=" * 72)
        self._log(f"OPERATION DEAD DROP - MISSION TRACE ({getattr(self.sim, 'name', 'unknown')})")
        self._log("=" * 72)
        self._log("[PRE-MISSION ML] Intel Live Scoring (Calibrated Classifier + Cost Thresholds):")
        for rep in self.belief_map.reports:
            self._log(
                f"  {rep.report_id}: cell={rep.cell} claim={rep.claim:<5} src={rep.source:<9} "
                f"P(acc)={rep.p_accurate:.3f} accept={rep.accepted}"
            )
        sig = self.belief_map.sigint_info
        self._log(
            f"[PRE-MISSION ML] SIGINT Clustering: eps={sig['best_eps']} "
            f"clusters={sig['n_clusters']} noise={sig['n_noise']} centroids={sig['centroids']}"
        )
        top_trilat = sorted(
            self.belief_map.trilat_info["grid_probs"].items(),
            key=lambda kv: kv[1],
            reverse=True,
        )[:3]
        top_file = sorted(
            self.belief_map.file_prior.items(),
            key=lambda kv: kv[1],
            reverse=True,
        )[:3]
        self._log(f"[PRE-MISSION ML] Trilateration Top-3: {[(c, round(p, 3)) for c, p in top_trilat]}")
        self._log(f"[PRE-MISSION ML] Fused File Prior Top-3: {[(c, round(p, 3)) for c, p in top_file]}")

    def step_and_decide(self, percept: dict) -> Action:
        """Process percept (TELL -> Infer -> ASK) and return next action."""
        pos: Cell = tuple(percept["pos"])
        has_file: bool = bool(percept["has_file"])
        actions_left: int = int(percept["actions_left"])

        self._log("-" * 72)
        self._log(
            f"[STEP {self.step_num}] PERCEPT: pos={pos} tremor={percept['tremor']} "
            f"signal={percept['signal']} has_file={has_file} "
            f"actions_left={actions_left} last={percept['last_result']}"
        )

        # 1. TELL Level 1 Propositional KB & run DPLL/UnitProp/Bounds inference
        prop_added = self.prop_kb.tell_percept(percept)
        prop_res = self.prop_kb.infer(mine_priors=self.belief_map.mine_prior)
        self.last_prop_res = prop_res

        # 2. TELL Level 2 FOL KB & run pure-FOL forward chaining first
        self.fol_kb.tell_percept(percept, unique_file_cell=prop_res.proven_file)
        fol_derived = self.fol_kb.forward_chain()
        self.fol_kb.sync_entailed_facts(
            prop_res.proven_safe, prop_res.proven_mines, prop_res.proven_file
        )
        fol_derived.extend(self.fol_kb.forward_chain())

        # 3. Rule 1 Fusion: Sensors Beat Intel
        newly_contra = self.belief_map.update_from_kb(
            prop_res.proven_safe,
            prop_res.proven_mines,
            prop_res.file_candidates,
            prop_res.mine_posteriors,
        )

        self._log(f"  TELL PropKB: {len(prop_added)} new literals/clauses ({prop_added[:6]})")
        if fol_derived:
            key_fol = [str(a) for a in fol_derived if a.pred in ("Safe", "Mine", "FileAt", "Retrievable")]
            self._log(f"  FOL ForwardChain derived {len(fol_derived)} facts; key={key_fol[:8]}")
        for rep in newly_contra:
            self._log(
                f"  [SENSOR BEATS INTEL] Dropped contradicted report {rep.report_id}: "
                f"{rep.claim} at {rep.cell} (src={rep.source}, P={rep.p_accurate:.3f})"
            )

        new_mines = set(prop_res.proven_mines) - self.prev_proven_mines
        for m in sorted(new_mines):
            self._log(
                ResolutionProofGenerator.format_prop_resolution(
                    "New Proven Mine", self.prop_kb, "Mine", m, True
                )
            )
            self._log(
                ResolutionProofGenerator.format_fol_proof(
                    "FOL Mine Derivation", Atom("Mine", (m,)), self.fol_kb
                )
            )
        self.prev_proven_mines = set(prop_res.proven_mines)

        if prop_res.proven_file is not None and prop_res.proven_file != self.prev_proven_file and not has_file:
            pf = prop_res.proven_file
            self._log(
                ResolutionProofGenerator.format_prop_resolution(
                    "File Localized", self.prop_kb, "File", pf, True
                )
            )
            self._log(
                ResolutionProofGenerator.format_fol_proof(
                    "FOL File & Safety", Atom("Safe", (pf,)), self.fol_kb
                )
            )
            self.prev_proven_file = pf

        # 4. Plan action via ai.planner.MissionPlanner
        plan = MissionPlanner.plan_next_action(
            pos=pos,
            has_file=has_file,
            actions_left=actions_left,
            visited=self.prop_kb.visited,
            proven_safe=set(prop_res.proven_safe),
            proven_mines=set(prop_res.proven_mines),
            file_candidates=set(prop_res.file_candidates),
            proven_file=prop_res.proven_file,
            mine_belief=self.belief_map.mine_belief,
            file_belief=self.belief_map.file_belief,
        )

        if plan.mode == "EXTRACT":
            ok_ret, ret_tree = self.fol_kb.backward_chain(Atom("Retrievable", (pos,)))
            self._log(f"  ASK BackwardChain Retrievable({pos}) -> {ok_ret}")
            for line in ret_tree[:6]:
                self._log(f"    | {line}")
            self._log(f"  ACTION: {plan.action}")
        elif plan.mode == "DIRECT_FILE" and plan.target is not None:
            ok_sv, _ = self.fol_kb.backward_chain(Atom("SafeToVisit", (plan.target,)))
            self._log(
                f"  ASK BackwardChain SafeToVisit({plan.target}) -> {ok_sv}; "
                f"{plan.reason} -> ACTION: {plan.action}"
            )
        elif plan.mode == "SAFE_EXPLORE" and plan.target is not None:
            ok_safe, _ = self.fol_kb.backward_chain(Atom("Safe", (plan.target,)))
            self._log(
                f"  ASK SafeExplore target={plan.target} FOL_Safe={ok_safe} "
                f"({plan.reason}) -> ACTION: {plan.action}"
            )
            if not ok_safe:
                self._log(
                    ResolutionProofGenerator.format_prop_resolution(
                        "DPLL/Resolution Safe", self.prop_kb, "Mine", plan.target, False
                    )
                )
        elif plan.mode == "CALCULATED_RISK":
            self._log(f"  [CALCULATED RISK MODE] {plan.reason}")
            self._log(f"  ACTION (Risk Route): {plan.action}")
        else:
            self._log(f"  ASK {plan.mode}: {plan.reason} -> ACTION: {plan.action}")

        self.step_num += 1
        return plan.action


def run(sim, trace_path: Optional[str] = None) -> None:
    """Main entry point called by the automated scorer and run_practice.py."""
    percept = sim.reset()
    agent = DeadDropAgent(sim)

    while not percept["mission_over"]:
        action = agent.step_and_decide(percept)
        percept = sim.step(action)

    agent._log("-" * 72)
    agent._log(f"MISSION COMPLETE: {sim.summary()}")

    out_path = trace_path
    if out_path is None and getattr(sim, "name", "") == "map_B":
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trace.log")
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(agent.trace_lines) + "\n")
