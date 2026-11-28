"""
Autonomous Agent for Operation DEAD DROP (`agent.py`).

Exposes `run(sim, trace_path=None)` as required by the automated scorer and
`run_practice.py`. Integrates:
  - Level 1 Propositional Logic KB + custom DPLL model checker + resolution prover
  - Level 2 First-Order Logic Horn-clause KB + unification + forward/backward chaining
  - Pre-mission ML fusion (Intel reliability classifier, DBSCAN/GMM SIGINT clustering,
    listening-post distance regression + trilateration) inside BayesianBeliefMap
  - Rule 1 enforcement (Sensors Beat Intel)
  - Two-phase planner (safe information-gain exploration -> extraction) with
    Calculated Risk fallback minimizing expected mission cost and Action Budget Guard
"""

from __future__ import annotations

from collections import deque
import math
import os
from typing import Dict, Iterable, List, Optional, Set, Tuple

from intel_ml import (
    COST_DETOUR_STEP,
    COST_FILE_MISSED,
    COST_MINE_HIT,
    DEFAULT_MODEL_PATH,
    BayesianBeliefMap,
)
from kb_fol import Atom, FOLKnowledgeBase, ResolutionProofGenerator
from kb_propositional import ALL_CELLS, PropositionalKB
from sim import DIRS, MP, SIZE, manhattan, neighbours

Cell = Tuple[int, int]
Action = Tuple[str, ...]

DELTA_TO_DIR: Dict[Tuple[int, int], str] = {v: k for k, v in DIRS.items()}


def _bfs_path(
    start: Cell,
    goals: Set[Cell],
    passable: Set[Cell],
) -> Optional[List[Cell]]:
    """Shortest path (list of cells including start and goal) through passable cells."""
    if start in goals:
        return [start]
    q: deque[Cell] = deque([start])
    parent: Dict[Cell, Optional[Cell]] = {start: None}
    while q:
        cur = q.popleft()
        for nxt in neighbours(cur):
            if nxt in parent:
                continue
            if nxt not in passable and nxt not in goals:
                continue
            parent[nxt] = cur
            if nxt in goals:
                path = [nxt]
                p = cur
                while p is not None:
                    path.append(p)
                    p = parent[p]
                path.reverse()
                return path
            q.append(nxt)
    return None


def _bfs_distances(start: Cell, passable: Set[Cell]) -> Dict[Cell, int]:
    """Shortest distances from `start` to all reachable cells in `passable`."""
    dist: Dict[Cell, int] = {start: 0}
    q: deque[Cell] = deque([start])
    while q:
        cur = q.popleft()
        d = dist[cur]
        for nxt in neighbours(cur):
            if nxt in passable and nxt not in dist:
                dist[nxt] = d + 1
                q.append(nxt)
    return dist


def _move_action(src: Cell, dst: Cell) -> Action:
    dr = dst[0] - src[0]
    dc = dst[1] - src[1]
    direction = DELTA_TO_DIR.get((dr, dc))
    if direction is None:
        raise ValueError(f"Non-adjacent move requested: {src} -> {dst}")
    return ("MOVE", direction)


def _signal_mutual_info(
    cell: Cell,
    file_candidates: Set[Cell],
    file_belief: Dict[Cell, float],
) -> Tuple[float, float, float]:
    """
    Compute exact mutual information I(File; Signal(cell)) = H(Signal(cell))
    since Signal(cell) is deterministic given File's cell:
      - d == 0: FOUND
      - d == 1: STRONG
      - d == 2: WEAK
      - d >= 3: NONE
    Returns (info_gain_bits, p_hit_at_cell, expected_dist_to_file).
    """
    p_hit = 0.0
    p_strong = 0.0
    p_weak = 0.0
    p_none = 0.0
    exp_dist = 0.0
    tot_w = 0.0

    for fc in file_candidates:
        w = max(1e-9, file_belief.get(fc, 0.0))
        tot_w += w
        d = manhattan(cell, fc)
        exp_dist += w * d
        if d == 0:
            p_hit += w
        elif d == 1:
            p_strong += w
        elif d == 2:
            p_weak += w
        else:
            p_none += w

    if tot_w <= 0.0:
        return 0.0, 0.0, float(manhattan(cell, MP))

    p_hit /= tot_w
    p_strong /= tot_w
    p_weak /= tot_w
    p_none /= tot_w
    exp_dist /= tot_w

    ent = 0.0
    for p in (p_hit, p_strong, p_weak, p_none):
        if p > 1e-12:
            ent -= p * math.log2(p)
    return ent, p_hit, exp_dist


class DeadDropAgent:
    """Hybrid Logic + Probabilistic/ML Autonomous Agent."""

    def __init__(self, sim, trace_lines: Optional[List[str]] = None) -> None:
        self.sim = sim
        self.prop_kb = PropositionalKB()
        self.fol_kb = FOLKnowledgeBase()
        self.trace_lines: List[str] = trace_lines if trace_lines is not None else []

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
        self.prev_proven_safe: Set[Cell] = set(self.prop_kb._proven_safe)
        self.prev_proven_file: Optional[Cell] = None
        self.planned_path: List[Cell] = []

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
        """Process percept (TELL -> Infer -> ASK) and choose next action."""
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

        # 2. TELL Level 2 FOL KB & run pure-FOL forward chaining first
        self.fol_kb.tell_percept(percept, unique_file_cell=prop_res.proven_file)
        fol_derived = self.fol_kb.forward_chain()
        # Bridge any additional non-Horn DPLL deductions (coupled tremors, global mine bounds)
        self.fol_kb.sync_entailed_facts(
            prop_res.proven_safe, prop_res.proven_mines, prop_res.proven_file
        )
        fol_derived_extra = self.fol_kb.forward_chain()
        fol_derived.extend(fol_derived_extra)

        # 3. Sensor-Beats-Intel Bayesian Fusion update
        newly_contra = self.belief_map.update_from_kb(
            prop_res.proven_safe,
            prop_res.proven_mines,
            prop_res.file_candidates,
            prop_res.mine_posteriors,
        )

        # Log TELLs & new deductions
        self._log(f"  TELL PropKB: {len(prop_added)} new literals/clauses ({prop_added[:6]})")
        if fol_derived:
            key_fol = [str(a) for a in fol_derived if a.pred in ("Safe", "Mine", "FileAt", "Retrievable")]
            self._log(f"  FOL ForwardChain derived {len(fol_derived)} facts; key={key_fol[:8]}")
        for rep in newly_contra:
            self._log(
                f"  [SENSOR BEATS INTEL] Dropped contradicted report {rep.report_id}: "
                f"{rep.claim} at {rep.cell} (src={rep.source}, P={rep.p_accurate:.3f})"
            )

        # Log non-trivial Resolution / FOL proofs for newly proven mines or unique file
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

        self.prev_proven_safe = set(prop_res.proven_safe)

        # 4. Plan action
        proven_safe = set(prop_res.proven_safe)
        proven_mines = set(prop_res.proven_mines)
        file_cands = set(prop_res.file_candidates)

        # Phase 2: Extraction
        if has_file:
            if pos == MP:
                ok_ret, ret_tree = self.fol_kb.backward_chain(Atom("Retrievable", (pos,)))
                self._log(f"  ASK BackwardChain Retrievable({pos}) -> {ok_ret}")
                for line in ret_tree[:6]:
                    self._log(f"    | {line}")
                self._log("  ACTION: ('EXTRACT',)")
                self.step_num += 1
                return ("EXTRACT",)

            path_home = _bfs_path(pos, {MP}, proven_safe)
            if path_home is None:
                # Fallback: allow visited cells (guaranteed safe)
                path_home = _bfs_path(pos, {MP}, self.prop_kb.visited | proven_safe)
            if path_home and len(path_home) >= 2:
                nxt = path_home[1]
                act = _move_action(pos, nxt)
                self._log(
                    f"  ASK Extraction Path to MP: {path_home} (len={len(path_home)-1}) -> ACTION: {act}"
                )
                self.step_num += 1
                return act

        # Phase 1: Search
        safe_dists = _bfs_distances(pos, proven_safe)
        reachable_safe = set(safe_dists.keys())
        mp_dists = _bfs_distances(MP, proven_safe)

        # Check if proven_file is known, proven_safe, and reachable within action budget
        if prop_res.proven_file is not None:
            pf = prop_res.proven_file
            if pf in reachable_safe and pf not in self.prop_kb.visited:
                ok_sv, sv_tree = self.fol_kb.backward_chain(Atom("SafeToVisit", (pf,)))
                path_to_file = _bfs_path(pos, {pf}, proven_safe)
                if path_to_file and len(path_to_file) >= 2:
                    nxt = path_to_file[1]
                    act = _move_action(pos, nxt)
                    self._log(
                        f"  ASK BackwardChain SafeToVisit({pf}) -> {ok_sv}; "
                        f"Direct safe route {path_to_file} -> ACTION: {act}"
                    )
                    self.step_num += 1
                    return act

        # Reachable proven_safe unvisited cells
        safe_unvisited = [
            c
            for c in reachable_safe
            if c not in self.prop_kb.visited
            and c in safe_dists
            and (safe_dists[c] + mp_dists.get(c, manhattan(c, MP)) + 1 <= actions_left)
        ]
        # Fallback if budget is super tight: still consider reachable safe unvisited
        if not safe_unvisited:
            safe_unvisited = [c for c in reachable_safe if c not in self.prop_kb.visited]

        if safe_unvisited:
            best_target: Optional[Cell] = None
            best_score = -float("inf")
            best_stats = (0.0, 0.0, 0.0, 0)

            for u in safe_unvisited:
                ig, p_hit, exp_d = _signal_mutual_info(
                    u, file_cands, self.belief_map.file_belief
                )
                unk_nbrs = sum(
                    1
                    for nb in neighbours(u)
                    if nb not in proven_safe and nb not in proven_mines
                )
                bfs_d = safe_dists[u]
                score = (
                    14.0 * p_hit
                    + 5.0 * ig
                    + 0.75 * unk_nbrs
                    - 0.90 * bfs_d
                    - 1.15 * exp_d
                )
                if score > best_score:
                    best_score = score
                    best_target = u
                    best_stats = (ig, p_hit, exp_d, bfs_d)

            assert best_target is not None
            ok_safe, safe_tree = self.fol_kb.backward_chain(Atom("Safe", (best_target,)))
            path = _bfs_path(pos, {best_target}, proven_safe)
            if path and len(path) >= 2:
                nxt = path[1]
                act = _move_action(pos, nxt)
                ig, p_hit, exp_d, bfs_d = best_stats
                self._log(
                    f"  ASK SafeExplore target={best_target} FOL_Safe={ok_safe} "
                    f"(IG={ig:.2f}b, P_file={p_hit:.3f}, E[d]={exp_d:.2f}, bfs={bfs_d}, "
                    f"cands={len(file_cands)}) -> path[1]={nxt} -> ACTION: {act}"
                )
                if not ok_safe:
                    self._log(
                        ResolutionProofGenerator.format_prop_resolution(
                            "DPLL/Resolution Safe", self.prop_kb, "Mine", best_target, False
                        )
                    )
                self.step_num += 1
                return act

        # ------------------------------------------------------------------
        # Calculated Risk Mode (no reachable proven_safe unvisited cells)
        # ------------------------------------------------------------------
        frontier_candidates: List[Tuple[Cell, Cell]] = []  # (target_cell, safe_anchor)
        seen_t: Set[Cell] = set()
        for s_cell in sorted(reachable_safe, key=lambda c: safe_dists[c]):
            for nb in neighbours(s_cell):
                if nb in proven_safe or nb in proven_mines or nb in seen_t:
                    continue
                seen_t.add(nb)
                frontier_candidates.append((nb, s_cell))

        # Ultimate fallback if somehow no frontier neighbor (e.g. completely boxed by mines)
        if not frontier_candidates:
            for nb in neighbours(pos):
                if nb not in proven_mines:
                    frontier_candidates.append((nb, pos))

        best_risk_cell: Optional[Cell] = None
        best_anchor: Cell = pos
        best_risk_score = float("inf")
        best_risk_diag = (0.0, 0.0, 0, 0.0)

        for cand, anchor in frontier_candidates:
            p_mine = self.belief_map.mine_belief.get(cand, 0.25)
            p_file = self.belief_map.file_belief.get(cand, 0.0)
            ig, _, _ = _signal_mutual_info(cand, file_cands, self.belief_map.file_belief)
            unk_nbrs = sum(
                1
                for nb in neighbours(cand)
                if nb not in proven_safe and nb not in proven_mines
            )
            bfs_d = safe_dists.get(anchor, 0) + 1
            risk_score = (
                p_mine * COST_MINE_HIT
                + bfs_d * COST_DETOUR_STEP
                - p_file * COST_FILE_MISSED
                - (1.0 - p_mine) * (2.0 * ig + 0.5 * unk_nbrs)
            )
            if risk_score < best_risk_score:
                best_risk_score = risk_score
                best_risk_cell = cand
                best_anchor = anchor
                best_risk_diag = (p_mine, p_file, bfs_d, ig)

        assert best_risk_cell is not None
        p_m, p_f, b_d, ig = best_risk_diag
        self._log(
            f"  [CALCULATED RISK MODE] No proven-safe unvisited cell reachable! "
            f"Selected {best_risk_cell} via anchor={best_anchor}: "
            f"P(Mine)={p_m:.4f} (cost*50={p_m*50:.2f}), P(File)={p_f:.4f} (gain*30={p_f*30:.2f}), "
            f"bfs_dist={b_d}, IG={ig:.2f}b, ExpectedRiskScore={best_risk_score:.2f}"
        )

        if pos == best_anchor:
            act = _move_action(pos, best_risk_cell)
        else:
            path = _bfs_path(pos, {best_anchor}, proven_safe)
            assert path and len(path) >= 2
            act = _move_action(pos, path[1])

        self._log(f"  ACTION (Risk Route): {act}")
        self.step_num += 1
        return act


def run(sim, trace_path: Optional[str] = None) -> None:
    """
    Main entry point called by the automated scorer and run_practice.py.
    """
    percept = sim.reset()
    agent = DeadDropAgent(sim)

    while not percept["mission_over"]:
        action = agent.step_and_decide(percept)
        percept = sim.step(action)

    agent._log("-" * 72)
    agent._log(f"MISSION COMPLETE: {sim.summary()}")

    # Automatically write trace.log on map_B (or whenever trace_path is given)
    out_path = trace_path
    if out_path is None and getattr(sim, "name", "") == "map_B":
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trace.log")
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(agent.trace_lines) + "\n")
