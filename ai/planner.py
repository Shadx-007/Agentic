"""
Mission Planning, Safe Routing, Information-Gain Selection & Risk Fallback (`ai/planner.py`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Set, Tuple

from sim import DIRS, MP, manhattan, neighbours

Cell = Tuple[int, int]
Action = Tuple[str, ...]

DELTA_TO_DIR: Dict[Tuple[int, int], str] = {v: k for k, v in DIRS.items()}

COST_MINE_HIT = 50.0
COST_FILE_MISSED = 30.0
COST_DETOUR_STEP = 1.0


def bfs_path(
    start: Cell,
    goals: Set[Cell],
    passable: Set[Cell],
) -> Optional[List[Cell]]:
    """Shortest path (list of cells from start to nearest goal) through passable cells."""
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


def bfs_distances(start: Cell, passable: Set[Cell]) -> Dict[Cell, int]:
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


def move_action(src: Cell, dst: Cell) -> Action:
    dr = dst[0] - src[0]
    dc = dst[1] - src[1]
    direction = DELTA_TO_DIR.get((dr, dc))
    if direction is None:
        raise ValueError(f"Non-adjacent move requested: {src} -> {dst}")
    return ("MOVE", direction)


def signal_mutual_info(
    cell: Cell,
    file_candidates: Set[Cell],
    file_belief: Dict[Cell, float],
) -> Tuple[float, float, float]:
    """
    Exact mutual information I(File; Signal(cell)) = H(Signal(cell)) since
    Signal(cell) is deterministic given the true file location.
    Returns (info_gain_bits, p_hit_at_cell, expected_dist_to_file).
    """
    p_hit = p_strong = p_weak = p_none = 0.0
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


@dataclass
class PlanStep:
    action: Action
    mode: str  # "EXTRACT", "RETURN_HOME", "DIRECT_FILE", "SAFE_EXPLORE", "CALCULATED_RISK"
    target: Optional[Cell]
    reason: str
    risk_details: Optional[Tuple[float, float, int, float, float]] = None


class MissionPlanner:
    """Two-phase BFS + Information-Gain + Risk-Aware Mission Planner."""

    @staticmethod
    def plan_next_action(
        pos: Cell,
        has_file: bool,
        actions_left: int,
        visited: Set[Cell],
        proven_safe: Set[Cell],
        proven_mines: Set[Cell],
        file_candidates: Set[Cell],
        proven_file: Optional[Cell],
        mine_belief: Dict[Cell, float],
        file_belief: Dict[Cell, float],
    ) -> PlanStep:
        # Phase 2: Extraction
        if has_file:
            if pos == MP:
                return PlanStep(("EXTRACT",), "EXTRACT", MP, "At MP with file")
            path_home = bfs_path(pos, {MP}, proven_safe)
            if path_home is None:
                path_home = bfs_path(pos, {MP}, visited | proven_safe)
            if path_home and len(path_home) >= 2:
                return PlanStep(
                    move_action(pos, path_home[1]),
                    "RETURN_HOME",
                    MP,
                    f"Extraction path {path_home} (len={len(path_home) - 1})",
                )

        # Phase 1: Search
        safe_dists = bfs_distances(pos, proven_safe)
        reachable_safe = set(safe_dists.keys())
        mp_dists = bfs_distances(MP, proven_safe)

        if proven_file is not None and proven_file in reachable_safe and proven_file not in visited:
            path_to_file = bfs_path(pos, {proven_file}, proven_safe)
            if path_to_file and len(path_to_file) >= 2:
                return PlanStep(
                    move_action(pos, path_to_file[1]),
                    "DIRECT_FILE",
                    proven_file,
                    f"Direct safe route {path_to_file}",
                )

        safe_unvisited = [
            c
            for c in reachable_safe
            if c not in visited
            and c in safe_dists
            and (safe_dists[c] + mp_dists.get(c, manhattan(c, MP)) + 1 <= actions_left)
        ]
        if not safe_unvisited:
            safe_unvisited = [c for c in reachable_safe if c not in visited]

        if safe_unvisited:
            best_target: Optional[Cell] = None
            best_score = -float("inf")
            best_stats = (0.0, 0.0, 0.0, 0)

            for u in safe_unvisited:
                ig, p_hit, exp_d = signal_mutual_info(u, file_candidates, file_belief)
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
            path = bfs_path(pos, {best_target}, proven_safe)
            assert path and len(path) >= 2
            ig, p_hit, exp_d, bfs_d = best_stats
            return PlanStep(
                move_action(pos, path[1]),
                "SAFE_EXPLORE",
                best_target,
                (
                    f"IG={ig:.2f}b, P_file={p_hit:.3f}, E[d]={exp_d:.2f}, "
                    f"bfs={bfs_d}, cands={len(file_candidates)}, next={path[1]}"
                ),
            )

        # Calculated Risk Mode
        frontier_candidates: List[Tuple[Cell, Cell]] = []
        seen_t: Set[Cell] = set()
        for s_cell in sorted(reachable_safe, key=lambda c: safe_dists[c]):
            for nb in neighbours(s_cell):
                if nb in proven_safe or nb in proven_mines or nb in seen_t:
                    continue
                seen_t.add(nb)
                frontier_candidates.append((nb, s_cell))

        if not frontier_candidates:
            # All reachable safe cells are visited and every boundary cell is a proven mine
            # (e.g. file walled off by mines). Head cleanly toward MP instead of oscillating.
            if pos != MP:
                path_home = bfs_path(pos, {MP}, visited | proven_safe)
                if path_home and len(path_home) >= 2:
                    return PlanStep(
                        move_action(pos, path_home[1]),
                        "CALCULATED_RISK",
                        MP,
                        f"File unreachable (surrounded by proven mines); returning toward MP via {path_home[1]}",
                    )
            for nb in neighbours(pos):
                if nb not in proven_mines:
                    frontier_candidates.append((nb, pos))

        best_risk_cell: Optional[Cell] = None
        best_anchor: Cell = pos
        best_risk_score = float("inf")
        best_diag = (0.0, 0.0, 0, 0.0, 0.0)

        for cand, anchor in frontier_candidates:
            p_mine = mine_belief.get(cand, 0.25)
            p_file = file_belief.get(cand, 0.0)
            ig, _, _ = signal_mutual_info(cand, file_candidates, file_belief)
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
                best_diag = (p_mine, p_file, bfs_d, ig, risk_score)

        assert best_risk_cell is not None
        if pos == best_anchor:
            act = move_action(pos, best_risk_cell)
        else:
            path = bfs_path(pos, {best_anchor}, proven_safe)
            assert path and len(path) >= 2
            act = move_action(pos, path[1])

        p_m, p_f, b_d, ig, r_sc = best_diag
        return PlanStep(
            act,
            "CALCULATED_RISK",
            best_risk_cell,
            (
                f"Selected {best_risk_cell} via anchor={best_anchor}: "
                f"P(Mine)={p_m:.4f} (cost*50={p_m*50:.2f}), P(File)={p_f:.4f} "
                f"(gain*30={p_f*30:.2f}), bfs_dist={b_d}, IG={ig:.2f}b, ExpectedRiskScore={r_sc:.2f}"
            ),
            risk_details=best_diag,
        )
