"""
Level 1 Propositional Logic Knowledge Base and custom SAT/DPLL/Resolution engine
for Operation DEAD DROP.

No external SAT/logic libraries (z3, pysat, sympy.logic, pyDatalog) are used.
Implements:
  - Full propositional encoding of Mine_r_c and File_r_c across the 8x8 grid
  - Percept TELLs (Tremor, Signal STRONG/WEAK/NONE, Visited, FoundFile)
  - Iterative unit propagation + global mine-count bounds (3..5 mines)
  - Frontier-scoped component-decomposed DPLL / backtracking model counter
    for exact entailment (Safe, Mine, FileCandidate) and posterior mine marginals
  - Propositional resolution refutation prover producing human-readable proofs
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import math
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from sim import MP, SIZE, manhattan, neighbours

Cell = Tuple[int, int]
ALL_CELLS: Tuple[Cell, ...] = tuple(
    (r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)
)
MIN_MINES = 3
MAX_MINES = 5


@dataclass(frozen=True)
class InferenceResult:
    """Snapshot of all propositional deductions and marginal probabilities."""
    proven_safe: FrozenSet[Cell]
    proven_mines: FrozenSet[Cell]
    file_candidates: FrozenSet[Cell]
    proven_file: Optional[Cell]
    mine_posteriors: Dict[Cell, float]
    contradiction: bool = False


class PropositionalKB:
    """
    Propositional Logic Knowledge Base with custom DPLL model checker
    and resolution refutation prover.
    """

    def __init__(self) -> None:
        # Symbol table: integer literal IDs (+/-) for fast CNF operations
        self._sym_to_id: Dict[str, int] = {}
        self._id_to_sym: Dict[int, str] = {}
        self._mine_var: Dict[Cell, int] = {}
        self._file_var: Dict[Cell, int] = {}

        for cell in ALL_CELLS:
            r, c = cell
            m_name = f"Mine_{r}_{c}"
            f_name = f"File_{r}_{c}"
            self._mine_var[cell] = self._register_symbol(m_name)
            self._file_var[cell] = self._register_symbol(f_name)

        # Reverse lookup from variable ID to ("Mine"|"File", cell)
        self._var_info: Dict[int, Tuple[str, Cell]] = {}
        for cell, vid in self._mine_var.items():
            self._var_info[vid] = ("Mine", cell)
        for cell, vid in self._file_var.items():
            self._var_info[vid] = ("File", cell)

        # CNF clause store: each clause is frozenset[int]
        self.clauses: List[FrozenSet[int]] = []
        self._clause_set: Set[FrozenSet[int]] = set()
        self.clause_sources: Dict[FrozenSet[int], str] = {}

        # Structured sensor observations for compact DPLL + reporting
        self.visited: Set[Cell] = set()
        self.tremor_obs: Dict[Cell, bool] = {}
        self.signal_obs: Dict[Cell, str] = {}
        self.has_file: bool = False
        self.found_file_cell: Optional[Cell] = None

        # Active tremor constraints: list of (observer_cell, tuple_of_neighbor_cells)
        self._tremor_clauses_cells: List[Tuple[Cell, Tuple[Cell, ...]]] = []

        # Cached unit/DPLL state
        self._mine_known: Dict[Cell, bool] = {}
        self._file_known: Dict[Cell, bool] = {}
        self._proven_safe: Set[Cell] = set()
        self._proven_mines: Set[Cell] = set()
        self._file_candidates: Set[Cell] = set(ALL_CELLS)

        self._init_domain_axioms()

    def _register_symbol(self, name: str) -> int:
        if name not in self._sym_to_id:
            vid = len(self._sym_to_id) + 1
            self._sym_to_id[name] = vid
            self._id_to_sym[vid] = name
        return self._sym_to_id[name]

    def lit_to_str(self, lit: int) -> str:
        name = self._id_to_sym[abs(lit)]
        return name if lit > 0 else f"~{name}"

    def clause_to_str(self, clause: Iterable[int]) -> str:
        lits = sorted(clause, key=lambda x: (abs(x), -x))
        if not lits:
            return "□ (EMPTY CLAUSE)"
        return " v ".join(self.lit_to_str(l) for l in lits)

    def add_clause(self, lits: Iterable[int], source: str) -> bool:
        """Add a clause (skipping tautologies and duplicates). Returns True if new."""
        lit_set = set(lits)
        # Check tautology: x and -x both present
        for l in lit_set:
            if -l in lit_set:
                return False
        frozen = frozenset(lit_set)
        if frozen in self._clause_set:
            return False
        self._clause_set.add(frozen)
        self.clauses.append(frozen)
        self.clause_sources[frozen] = source
        return True

    def _init_domain_axioms(self) -> None:
        """Encode immutable rules of Operation DEAD DROP."""
        # MP and its two immediate neighbors are always mine-free
        for safe_cell in ((1, 1), (1, 2), (2, 1)):
            self.add_clause([-self._mine_var[safe_cell]], "Axiom_StartClear")
            self._mine_known[safe_cell] = False
            self._proven_safe.add(safe_cell)

        # MP never hides the file (agent starts at MP without file)
        self.add_clause([-self._file_var[MP]], "Axiom_FileNotAtMP")
        self._file_known[MP] = False
        self._file_candidates.discard(MP)

        # Mutual exclusion: ~(Mine_r_c & File_r_c) == (~Mine_r_c v ~File_r_c)
        for cell in ALL_CELLS:
            self.add_clause(
                [-self._mine_var[cell], -self._file_var[cell]],
                f"Axiom_Mutex_{cell[0]}_{cell[1]}",
            )

        # At least one file cell globally
        self.add_clause(
            [self._file_var[c] for c in ALL_CELLS if c != MP],
            "Axiom_AtLeastOneFile",
        )

    def tell_percept(self, percept: dict) -> List[str]:
        """
        Update KB with a new percept from sim.reset() or sim.step().
        Returns a list of newly asserted human-readable facts/clauses.
        """
        pos: Cell = tuple(percept["pos"])
        tremor: bool = bool(percept["tremor"])
        signal: str = str(percept["signal"])
        has_file: bool = bool(percept["has_file"])
        alive: bool = bool(percept["agent_alive"])
        last_result: str = str(percept.get("last_result", ""))

        added_msgs: List[str] = []
        self.visited.add(pos)

        if not alive:
            # Agent stepped on a mine
            if self.add_clause([self._mine_var[pos]], f"Observed_Mine_{pos[0]}_{pos[1]}"):
                added_msgs.append(f"Mine_{pos[0]}_{pos[1]}")
            self._mine_known[pos] = True
            self._proven_mines.add(pos)
            self._proven_safe.discard(pos)
            return added_msgs

        # Alive at pos => ~Mine_pos
        if self.add_clause([-self._mine_var[pos]], f"Visited_Alive_{pos[0]}_{pos[1]}"):
            added_msgs.append(f"~Mine_{pos[0]}_{pos[1]}")
        self._mine_known[pos] = False
        self._proven_safe.add(pos)

        # Tremor constraints
        if pos not in self.tremor_obs:
            self.tremor_obs[pos] = tremor
            nbrs = tuple(neighbours(pos))
            if not tremor:
                # ~Tremor => AND(~Mine_n)
                src = f"NoTremor_{pos[0]}_{pos[1]}"
                for n in nbrs:
                    if self.add_clause([-self._mine_var[n]], src):
                        added_msgs.append(f"~Mine_{n[0]}_{n[1]}")
                    self._mine_known[n] = False
                    self._proven_safe.add(n)
            else:
                # Tremor => OR(Mine_n)
                src = f"Tremor_{pos[0]}_{pos[1]}"
                lits = [self._mine_var[n] for n in nbrs]
                if self.add_clause(lits, src):
                    added_msgs.append(self.clause_to_str(lits))
                self._tremor_clauses_cells.append((pos, nbrs))

        # File / Signal constraints
        if has_file:
            self.has_file = True
            if last_result == "FOUND_FILE" or self.found_file_cell is None:
                self.found_file_cell = pos
                src = f"FoundFile_{pos[0]}_{pos[1]}"
                if self.add_clause([self._file_var[pos]], src):
                    added_msgs.append(f"File_{pos[0]}_{pos[1]}")
                self._file_known[pos] = True
                for c in ALL_CELLS:
                    if c != pos:
                        self.add_clause([-self._file_var[c]], src)
                        self._file_known[c] = False
                self._file_candidates = {pos}
        else:
            # Did not pick up file here => ~File_pos
            if self.add_clause([-self._file_var[pos]], f"Visited_NoFile_{pos[0]}_{pos[1]}"):
                added_msgs.append(f"~File_{pos[0]}_{pos[1]}")
            self._file_known[pos] = False
            self._file_candidates.discard(pos)

            if pos not in self.signal_obs:
                self.signal_obs[pos] = signal
                d1 = {c for c in ALL_CELLS if manhattan(pos, c) == 1}
                d2 = {c for c in ALL_CELLS if manhattan(pos, c) == 2}
                if signal == "STRONG":
                    src = f"Signal_STRONG_{pos[0]}_{pos[1]}"
                    lits = [self._file_var[c] for c in sorted(d1)]
                    if self.add_clause(lits, src):
                        added_msgs.append(self.clause_to_str(lits))
                    for c in ALL_CELLS:
                        if c not in d1:
                            self.add_clause([-self._file_var[c]], src)
                            self._file_known[c] = False
                            self._file_candidates.discard(c)
                elif signal == "WEAK":
                    src = f"Signal_WEAK_{pos[0]}_{pos[1]}"
                    lits = [self._file_var[c] for c in sorted(d2)]
                    if self.add_clause(lits, src):
                        added_msgs.append(self.clause_to_str(lits))
                    for c in ALL_CELLS:
                        if c not in d2:
                            self.add_clause([-self._file_var[c]], src)
                            self._file_known[c] = False
                            self._file_candidates.discard(c)
                elif signal == "NONE":
                    src = f"Signal_NONE_{pos[0]}_{pos[1]}"
                    for c in sorted(d1 | d2):
                        if self.add_clause([-self._file_var[c]], src):
                            added_msgs.append(f"~File_{c[0]}_{c[1]}")
                        self._file_known[c] = False
                        self._file_candidates.discard(c)

        return added_msgs

    def infer(self, mine_priors: Optional[Dict[Cell, float]] = None) -> InferenceResult:
        """
        Run full propositional inference:
          1. Iterative unit propagation (clauses + mutex + ExactlyOne(File) + global mine bounds)
          2. Connected-component DPLL model enumeration on coupled frontier tremor clauses
          3. Global mine-count DP coupling components + unconstrained cells
          4. Exact marginal posterior computation P(Mine_c | KB, priors)
        """
        mine_assign: Dict[Cell, bool] = dict(self._mine_known)
        file_assign: Dict[Cell, bool] = dict(self._file_known)

        # Step 1: Fixpoint Unit Propagation
        changed = True
        contradiction = False
        while changed:
            changed = False

            # Mutual exclusion: File_c => ~Mine_c, Mine_c => ~File_c
            for cell in ALL_CELLS:
                if file_assign.get(cell) is True:
                    if mine_assign.get(cell) is True:
                        contradiction = True
                    elif cell not in mine_assign:
                        mine_assign[cell] = False
                        changed = True
                if mine_assign.get(cell) is True:
                    if file_assign.get(cell) is True:
                        contradiction = True
                    elif cell not in file_assign:
                        file_assign[cell] = False
                        changed = True

            # ExactlyOne(File) when file not yet found
            if not self.has_file:
                f_cands = [c for c in ALL_CELLS if file_assign.get(c) is not False]
                if len(f_cands) == 0:
                    contradiction = True
                elif len(f_cands) == 1:
                    fc = f_cands[0]
                    if file_assign.get(fc) is not True:
                        file_assign[fc] = True
                        for other in ALL_CELLS:
                            if other != fc:
                                file_assign[other] = False
                        changed = True

            # Active tremor clause unit propagation
            for _, nbrs in self._tremor_clauses_cells:
                if any(mine_assign.get(n) is True for n in nbrs):
                    continue
                unk = [n for n in nbrs if n not in mine_assign]
                if len(unk) == 0:
                    contradiction = True
                elif len(unk) == 1:
                    mine_assign[unk[0]] = True
                    changed = True

            # Global mine count bounds [MIN_MINES, MAX_MINES]
            known_m = sum(1 for v in mine_assign.values() if v is True)
            unk_cells = [c for c in ALL_CELLS if c not in mine_assign]
            if known_m > MAX_MINES or known_m + len(unk_cells) < MIN_MINES:
                contradiction = True
            elif known_m == MAX_MINES and unk_cells:
                for c in unk_cells:
                    mine_assign[c] = False
                changed = True
            elif known_m + len(unk_cells) == MIN_MINES and unk_cells:
                for c in unk_cells:
                    mine_assign[c] = True
                changed = True

        # Persist unit-propagated deductions back to KB CNF
        for c, val in mine_assign.items():
            if c not in self._mine_known:
                self._mine_known[c] = val
                lit = self._mine_var[c] if val else -self._mine_var[c]
                self.add_clause([lit], "UnitProp_Mine")
        for c, val in file_assign.items():
            if c not in self._file_known:
                self._file_known[c] = val
                lit = self._file_var[c] if val else -self._file_var[c]
                self.add_clause([lit], "UnitProp_File")

        file_candidates = {c for c in ALL_CELLS if file_assign.get(c) is not False}
        proven_file: Optional[Cell] = self.found_file_cell
        if not self.has_file and len(file_candidates) == 1:
            proven_file = next(iter(file_candidates))

        if contradiction:
            post = {c: (1.0 if mine_assign.get(c) else 0.0) for c in ALL_CELLS}
            return InferenceResult(
                proven_safe=frozenset(c for c, v in mine_assign.items() if v is False),
                proven_mines=frozenset(c for c, v in mine_assign.items() if v is True),
                file_candidates=frozenset(file_candidates),
                proven_file=proven_file,
                mine_posteriors=post,
                contradiction=True,
            )

        # Step 2: Build active tremor constraints over unknown cells
        active_clauses: List[Tuple[Cell, ...]] = []
        seen_ac: Set[FrozenSet[Cell]] = set()
        for _, nbrs in self._tremor_clauses_cells:
            if any(mine_assign.get(n) is True for n in nbrs):
                continue
            unk = tuple(sorted(n for n in nbrs if n not in mine_assign))
            f_unk = frozenset(unk)
            if unk and f_unk not in seen_ac:
                seen_ac.add(f_unk)
                active_clauses.append(unk)

        # Connected components of frontier variables
        adj: Dict[Cell, Set[Cell]] = defaultdict(set)
        frontier_vars: Set[Cell] = set()
        for cl in active_clauses:
            for c in cl:
                frontier_vars.add(c)
            for i in range(len(cl)):
                for j in range(i + 1, len(cl)):
                    adj[cl[i]].add(cl[j])
                    adj[cl[j]].add(cl[i])

        components: List[List[Cell]] = []
        visited_v: Set[Cell] = set()
        for v in sorted(frontier_vars):
            if v in visited_v:
                continue
            comp: List[Cell] = []
            stack = [v]
            visited_v.add(v)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in adj[cur]:
                    if nxt not in visited_v:
                        visited_v.add(nxt)
                        stack.append(nxt)
            comp.sort()
            components.append(comp)

        known_mines_count = sum(1 for v in mine_assign.values() if v is True)
        unknown_all = [c for c in ALL_CELLS if c not in mine_assign]
        unconstrained_cells = [c for c in unknown_all if c not in frontier_vars]

        # Prior probabilities per unknown cell (clipped safely away from 0/1)
        default_prior = max(
            0.01,
            min(0.5, (4.0 - known_mines_count) / max(1, len(unknown_all))),
        )
        priors: Dict[Cell, float] = {}
        for c in unknown_all:
            p = mine_priors.get(c, default_prior) if mine_priors else default_prior
            priors[c] = min(0.95, max(0.01, float(p)))

        # Step 3: Enumerate valid DPLL models per component
        max_rem_mines = MAX_MINES - known_mines_count
        min_rem_mines = max(0, MIN_MINES - known_mines_count)

        # Map each component to its list of valid models: (assignment_dict, k_mines, weight)
        comp_models: List[List[Tuple[Tuple[int, ...], int, float]]] = []
        comp_var_lists: List[List[Cell]] = []
        exact_all = True

        for comp in components:
            comp_set = set(comp)
            comp_clauses = [cl for cl in active_clauses if cl[0] in comp_set]
            comp_var_lists.append(comp)
            if len(comp) <= 18:
                models = self._enumerate_component_dpll(
                    comp,
                    comp_clauses,
                    max_rem_mines,
                    priors,
                    file_candidates if not self.has_file else set(),
                )
                comp_models.append(models)
            else:
                # Fallback for unexpectedly huge coupled component: DPLL SAT + importance sampling
                exact_all = False
                models = self._sample_large_component(
                    comp, comp_clauses, max_rem_mines, priors, n_samples=1500
                )
                comp_models.append(models)

        # Step 4: Global mine-count DP across components + unconstrained cells
        # Count distribution over unconstrained cells: dp_unconst[k] = total prior weight for k mines
        dp_unconst = self._unconstrained_mine_dp(unconstrained_cells, priors, max_rem_mines)

        # Compute weight distribution per component: comp_k_weights[i][k] = sum of model weights with k mines
        comp_k_weights: List[Dict[int, float]] = []
        for models in comp_models:
            kw: Dict[int, float] = defaultdict(float)
            for _, k, w in models:
                kw[k] += w
            comp_k_weights.append(kw)

        # Total posterior marginals
        posteriors: Dict[Cell, float] = {
            c: (1.0 if val else 0.0) for c, val in mine_assign.items()
        }

        # For each component i, compute DP of all OTHER components + unconstrained cells
        n_comp = len(comp_models)
        for i in range(n_comp):
            other_dp: Dict[int, float] = dict(dp_unconst)
            for j in range(n_comp):
                if j == i:
                    continue
                other_dp = self._convolve_k_dp(other_dp, comp_k_weights[j], max_rem_mines)

            var_list = comp_var_lists[i]
            models = comp_models[i]
            total_w = 0.0
            var_true_w = [0.0] * len(var_list)
            var_seen_true = [False] * len(var_list)
            var_seen_false = [False] * len(var_list)

            for assign_bits, k_i, w_i in models:
                # Sum weights of valid completions for remaining mine counts in [min_rem - k_i, max_rem - k_i]
                comp_valid_w = 0.0
                lo = min_rem_mines - k_i
                hi = max_rem_mines - k_i
                for k_other, w_other in other_dp.items():
                    if lo <= k_other <= hi and w_other > 0.0:
                        comp_valid_w += w_other
                if comp_valid_w <= 0.0:
                    continue
                joint_w = w_i * comp_valid_w
                total_w += joint_w
                for idx, bit in enumerate(assign_bits):
                    if bit:
                        var_true_w[idx] += joint_w
                        var_seen_true[idx] = True
                    else:
                        var_seen_false[idx] = True

            if total_w > 0.0:
                for idx, cell in enumerate(var_list):
                    p = var_true_w[idx] / total_w
                    posteriors[cell] = p
                    if exact_all:
                        if not var_seen_true[idx]:
                            mine_assign[cell] = False
                            posteriors[cell] = 0.0
                        elif not var_seen_false[idx]:
                            mine_assign[cell] = True
                            posteriors[cell] = 1.0
            else:
                for cell in var_list:
                    posteriors[cell] = priors[cell]

        # Compute exact posterior for unconstrained cells
        all_comp_dp: Dict[int, float] = {0: 1.0}
        for kw in comp_k_weights:
            all_comp_dp = self._convolve_k_dp(all_comp_dp, kw, max_rem_mines)

        if unconstrained_cells:
            # For unconstrained cell c, compute DP without c, then combine
            for c in unconstrained_cells:
                p_c = priors[c]
                dp_without_c = self._unconstrained_mine_dp(
                    [u for u in unconstrained_cells if u != c], priors, max_rem_mines
                )
                dp_rest = self._convolve_k_dp(all_comp_dp, dp_without_c, max_rem_mines)
                w_false = sum(
                    w for k, w in dp_rest.items() if min_rem_mines <= k <= max_rem_mines
                ) * (1.0 - p_c)
                w_true = sum(
                    w for k, w in dp_rest.items() if min_rem_mines <= k + 1 <= max_rem_mines
                ) * p_c
                denom = w_false + w_true
                if denom > 0:
                    posteriors[c] = w_true / denom
                    if w_true == 0.0 and exact_all:
                        mine_assign[c] = False
                        posteriors[c] = 0.0
                    elif w_false == 0.0 and exact_all:
                        mine_assign[c] = True
                        posteriors[c] = 1.0
                else:
                    posteriors[c] = p_c

        # Persist newly entailed Safe / Mine cells from DPLL
        for c, val in mine_assign.items():
            if c not in self._mine_known:
                self._mine_known[c] = val
                lit = self._mine_var[c] if val else -self._mine_var[c]
                self.add_clause([lit], "DPLL_Entailment")

        self._proven_safe = {c for c, v in mine_assign.items() if v is False}
        self._proven_mines = {c for c, v in mine_assign.items() if v is True}
        self._file_candidates = set(file_candidates)

        # If DPLL revealed a proven mine among file_candidates, eliminate it
        for m_cell in self._proven_mines:
            if m_cell in self._file_candidates and not self.has_file:
                self._file_candidates.discard(m_cell)
                self._file_known[m_cell] = False
                self.add_clause([-self._file_var[m_cell]], "DPLL_MineExcludesFile")
        if not self.has_file and len(self._file_candidates) == 1:
            proven_file = next(iter(self._file_candidates))
            self._file_known[proven_file] = True
            self.add_clause([self._file_var[proven_file]], "UniqueFileCandidate")
            if proven_file not in self._mine_known:
                self._mine_known[proven_file] = False
                self._proven_safe.add(proven_file)
                posteriors[proven_file] = 0.0
                self.add_clause([-self._mine_var[proven_file]], "UniqueFileIsSafe")

        return InferenceResult(
            proven_safe=frozenset(self._proven_safe),
            proven_mines=frozenset(self._proven_mines),
            file_candidates=frozenset(self._file_candidates),
            proven_file=proven_file,
            mine_posteriors=posteriors,
            contradiction=False,
        )

    def _enumerate_component_dpll(
        self,
        comp_vars: List[Cell],
        comp_clauses: List[Tuple[Cell, ...]],
        max_mines: int,
        priors: Dict[Cell, float],
        file_candidates: Set[Cell],
    ) -> List[Tuple[Tuple[int, ...], int, float]]:
        """
        DPLL backtracking with unit propagation to enumerate all satisfying
        assignments of a coupled frontier tremor component.
        """
        n = len(comp_vars)
        idx_map = {c: i for i, c in enumerate(comp_vars)}
        clauses_idx: List[Tuple[int, ...]] = [
            tuple(idx_map[c] for c in cl) for cl in comp_clauses
        ]
        # Mutual exclusion check if ALL remaining file candidates lie inside this component
        fc_indices: Optional[Tuple[int, ...]] = None
        if file_candidates and file_candidates.issubset(idx_map.keys()):
            fc_indices = tuple(idx_map[c] for c in file_candidates)

        p_true = [priors[c] for c in comp_vars]
        p_false = [1.0 - priors[c] for c in comp_vars]

        # Var-to-clauses adjacency for fast unit propagation
        var_clauses: List[List[int]] = [[] for _ in range(n)]
        for ci, cl in enumerate(clauses_idx):
            for vi in cl:
                var_clauses[vi].append(ci)

        results: List[Tuple[Tuple[int, ...], int, float]] = []
        assign = [-1] * n  # -1 = unassigned, 0 = False, 1 = True

        def propagate_and_search(k_mines: int) -> None:
            if k_mines > max_mines:
                return
            trail: List[int] = []
            queue: List[int] = []

            # Initial unit scan over unsatisfied clauses
            for cl in clauses_idx:
                sat = False
                unk_v = -1
                unk_cnt = 0
                for vi in cl:
                    val = assign[vi]
                    if val == 1:
                        sat = True
                        break
                    elif val == -1:
                        unk_v = vi
                        unk_cnt += 1
                if not sat:
                    if unk_cnt == 0:
                        return
                    if unk_cnt == 1 and assign[unk_v] == -1:
                        assign[unk_v] = 1
                        trail.append(unk_v)
                        queue.append(unk_v)
                        k_mines += 1
                        if k_mines > max_mines:
                            for tv in trail:
                                assign[tv] = -1
                            return

            # If k_mines hits max_mines, all unassigned vars must be 0
            if k_mines == max_mines:
                for vi in range(n):
                    if assign[vi] == -1:
                        assign[vi] = 0
                        trail.append(vi)
                        queue.append(vi)

            # Check affected clauses from newly assigned variables
            q_idx = 0
            conflict = False
            while q_idx < len(queue) and not conflict:
                v_changed = queue[q_idx]
                q_idx += 1
                for ci in var_clauses[v_changed]:
                    cl = clauses_idx[ci]
                    sat = False
                    unk_v = -1
                    unk_cnt = 0
                    for vi in cl:
                        val = assign[vi]
                        if val == 1:
                            sat = True
                            break
                        elif val == -1:
                            unk_v = vi
                            unk_cnt += 1
                    if not sat:
                        if unk_cnt == 0:
                            conflict = True
                            break
                        if unk_cnt == 1 and assign[unk_v] == -1:
                            assign[unk_v] = 1
                            trail.append(unk_v)
                            queue.append(unk_v)
                            k_mines += 1
                            if k_mines > max_mines:
                                conflict = True
                                break

            if not conflict:
                # Pick next unassigned variable (most constrained first)
                best_v = -1
                best_deg = -1
                for vi in range(n):
                    if assign[vi] == -1:
                        deg = len(var_clauses[vi])
                        if deg > best_deg:
                            best_deg = deg
                            best_v = vi

                if best_v == -1:
                    # Check file candidate constraint if applicable
                    valid_fc = True
                    if fc_indices is not None:
                        if all(assign[fi] == 1 for fi in fc_indices):
                            valid_fc = False
                    if valid_fc:
                        w = 1.0
                        for vi, val in enumerate(assign):
                            w *= p_true[vi] if val == 1 else p_false[vi]
                        results.append((tuple(assign), k_mines, w))
                else:
                    # Branch 0 (safe) then 1 (mine)
                    assign[best_v] = 0
                    propagate_and_search(k_mines)
                    assign[best_v] = 1
                    propagate_and_search(k_mines + 1)
                    assign[best_v] = -1

            for tv in trail:
                assign[tv] = -1

        propagate_and_search(0)
        return results

    def _sample_large_component(
        self,
        comp_vars: List[Cell],
        comp_clauses: List[Tuple[Cell, ...]],
        max_mines: int,
        priors: Dict[Cell, float],
        n_samples: int = 1500,
    ) -> List[Tuple[Tuple[int, ...], int, float]]:
        """Fallback importance sampler if a coupled component exceeds 18 variables."""
        import random

        rng = random.Random(42)
        n = len(comp_vars)
        idx_map = {c: i for i, c in enumerate(comp_vars)}
        clauses_idx = [tuple(idx_map[c] for c in cl) for cl in comp_clauses]
        models: List[Tuple[Tuple[int, ...], int, float]] = []
        for _ in range(n_samples):
            bits = [1 if rng.random() < priors[c] else 0 for c in comp_vars]
            k = sum(bits)
            if k > max_mines:
                continue
            if all(any(bits[vi] == 1 for vi in cl) for cl in clauses_idx):
                models.append((tuple(bits), k, 1.0))
        if not models:
            # Ensure at least one fallback model
            bits = [0] * n
            for cl in clauses_idx:
                if not any(bits[vi] == 1 for vi in cl):
                    bits[cl[0]] = 1
            models.append((tuple(bits), sum(bits), 1.0))
        return models

    @staticmethod
    def _unconstrained_mine_dp(
        cells: Sequence[Cell], priors: Dict[Cell, float], max_k: int
    ) -> Dict[int, float]:
        """Poisson-binomial DP for total prior weight of k mines in unconstrained cells."""
        dp: Dict[int, float] = {0: 1.0}
        for c in cells:
            p = priors[c]
            q = 1.0 - p
            nxt: Dict[int, float] = defaultdict(float)
            for k, w in dp.items():
                nxt[k] += w * q
                if k + 1 <= max_k:
                    nxt[k + 1] += w * p
            dp = nxt
        return dict(dp)

    @staticmethod
    def _convolve_k_dp(
        dp1: Dict[int, float], dp2: Dict[int, float], max_k: int
    ) -> Dict[int, float]:
        out: Dict[int, float] = defaultdict(float)
        for k1, w1 in dp1.items():
            for k2, w2 in dp2.items():
                ks = k1 + k2
                if ks <= max_k:
                    out[ks] += w1 * w2
        return dict(out)

    # ------------------------------------------------------------------
    # Propositional Resolution Refutation Prover
    # ------------------------------------------------------------------

    def prove_by_resolution(
        self,
        var_type: str,
        cell: Cell,
        truth_value: bool,
        max_steps: int = 300,
    ) -> Tuple[bool, List[str]]:
        """
        Prove a literal (e.g. ~Mine_3_4, Mine_4_6, File_8_1) by propositional
        resolution refutation.
        Negates the goal, selects relevant local clauses, and searches for
        the empty clause □ via unit-first set-of-support resolution.
        Returns (proven: bool, proof_steps: list[str]).
        """
        if var_type == "Mine":
            goal_lit = self._mine_var[cell] if truth_value else -self._mine_var[cell]
        elif var_type == "File":
            goal_lit = self._file_var[cell] if truth_value else -self._file_var[cell]
        else:
            raise ValueError(f"Unknown var_type: {var_type}")

        neg_goal = frozenset([-goal_lit])
        target_var = abs(goal_lit)

        # Select relevant clauses: unit clauses + clauses within 3 hops of target_var
        relevant_vars: Set[int] = {target_var}
        for _ in range(3):
            expand: Set[int] = set()
            for cl in self.clauses:
                if len(cl) <= 6 and any(abs(l) in relevant_vars for l in cl):
                    for l in cl:
                        expand.add(abs(l))
            relevant_vars |= expand

        # Keep small/relevant raw axiom & percept clauses (exclude cached UnitProp/DPLL memos
        # so resolution produces genuine multi-step sensor-to-refutation proofs).
        base_clauses: List[FrozenSet[int]] = []
        for cl in self.clauses:
            src = self.clause_sources.get(cl, "")
            if src.startswith(("UnitProp_", "DPLL_", "UniqueFile")):
                continue
            if len(cl) == 1 and abs(next(iter(cl))) in relevant_vars:
                base_clauses.append(cl)
            elif len(cl) <= 8 and any(abs(l) in relevant_vars for l in cl):
                base_clauses.append(cl)
            elif var_type == "File" and src.startswith("Axiom_AtLeastOneFile"):
                base_clauses.append(cl)

        # Track derivation provenance: clause -> (idx, source_or_parents)
        all_cl: List[FrozenSet[int]] = []
        cl_index: Dict[FrozenSet[int], int] = {}
        parents: Dict[int, Tuple[str, Optional[Tuple[int, int]]]] = {}

        def register(cl: FrozenSet[int], origin: str, par: Optional[Tuple[int, int]] = None) -> int:
            if cl in cl_index:
                return cl_index[cl]
            idx = len(all_cl)
            all_cl.append(cl)
            cl_index[cl] = idx
            parents[idx] = (origin, par)
            return idx

        for cl in base_clauses:
            register(cl, self.clause_sources.get(cl, "KB"))

        neg_idx = register(neg_goal, f"NegatedGoal(~{self.lit_to_str(goal_lit)})")

        # Unit-first set-of-support resolution queue
        sos_indices: List[int] = [neg_idx]
        # Also seed any unit clauses that resolve directly with clauses containing target_var
        for i, cl in enumerate(all_cl):
            if len(cl) <= 4 and (goal_lit in cl or -goal_lit in cl):
                if i not in sos_indices:
                    sos_indices.append(i)

        # Fast index: literal -> list of clause indices containing literal
        lit_to_clauses: Dict[int, List[int]] = defaultdict(list)
        for i, cl in enumerate(all_cl):
            for l in cl:
                lit_to_clauses[l].append(i)

        steps = 0
        empty_idx: Optional[int] = None

        # Prioritize shortest clauses (unit resolution first)
        sos_set = set(sos_indices)
        while sos_indices and steps < max_steps:
            # Pop shortest clause from SOS
            sos_indices.sort(key=lambda idx: len(all_cl[idx]))
            ci = sos_indices.pop(0)
            c1 = all_cl[ci]

            for l in c1:
                candidates = list(lit_to_clauses.get(-l, []))
                # Prefer shorter partner clauses
                candidates.sort(key=lambda idx: len(all_cl[idx]))
                for cj in candidates:
                    c2 = all_cl[cj]
                    # Check single-literal resolution (skip tautological resolvents)
                    resolvent_set = (c1 - {l}) | (c2 - {-l})
                    if any(-rl in resolvent_set for rl in resolvent_set):
                        continue
                    # Limit clause growth to stay crisp
                    if len(resolvent_set) > 8 and len(c1) > 1 and len(c2) > 1:
                        continue
                    resolvent = frozenset(resolvent_set)
                    steps += 1
                    if resolvent not in cl_index:
                        rk = register(resolvent, "Resolve", (ci, cj))
                        for rl in resolvent:
                            lit_to_clauses[rl].append(rk)
                        if len(resolvent) == 0:
                            empty_idx = rk
                            break
                        sos_indices.append(rk)
                        sos_set.add(rk)
                    if steps >= max_steps:
                        break
                if empty_idx is not None or steps >= max_steps:
                    break
            if empty_idx is not None:
                break

        if empty_idx is None:
            return False, []

        # Reconstruct minimal proof DAG topologically
        needed: Set[int] = set()
        stack = [empty_idx]
        while stack:
            cur = stack.pop()
            if cur in needed:
                continue
            needed.add(cur)
            _, par = parents[cur]
            if par is not None:
                stack.append(par[0])
                stack.append(par[1])

        ordered = sorted(needed)
        step_num_map = {idx: n + 1 for n, idx in enumerate(ordered)}
        proof_lines: List[str] = []
        for idx in ordered:
            snum = step_num_map[idx]
            origin, par = parents[idx]
            cstr = self.clause_to_str(all_cl[idx])
            if par is None:
                proof_lines.append(f"[{snum}] {cstr}  ({origin})")
            else:
                p1, p2 = step_num_map[par[0]], step_num_map[par[1]]
                proof_lines.append(f"[{snum}] {cstr}  (Resolve [{p1}], [{p2}])")

        return True, proof_lines

    def ask_safe(self, cell: Cell) -> bool:
        return cell in self._proven_safe

    def ask_mine(self, cell: Cell) -> bool:
        return cell in self._proven_mines

    def ask_file_candidate(self, cell: Cell) -> bool:
        return cell in self._file_candidates
