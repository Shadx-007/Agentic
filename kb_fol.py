"""
Level 2 First-Order Logic (FOL) Knowledge Base, Unification, Forward Chaining,
Backward Chaining, and Resolution Proof Formatter for Operation DEAD DROP.

No external logic engines (pyDatalog, z3, pysat, sympy.logic) are used.
Implements from scratch:
  - Term/Atom representation with variables and ground grid constants
  - unify(expr1, expr2, subst) with occurs-check & substitute(theta, expr)
  - Declarative Horn-clause rules for safety, mine deduction, file elimination,
    and reachability / retrievability
  - forward_chain(kb, facts) deriving all entailed ground atoms with provenance
  - backward_chain(kb, goal) returning (proven: bool, proof_tree: list[str])
  - ResolutionProofGenerator formatting both FOL derivations and propositional
    resolution refutations for trace.log
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from sim import MP, SIZE, manhattan, neighbours

Cell = Tuple[int, int]
ALL_CELLS: Tuple[Cell, ...] = tuple(
    (r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)
)


@dataclass(frozen=True)
class Atom:
    """First-order atomic predicate, e.g. Atom('Safe', ((3, 4),)) or Atom('Adjacent', ('x', 'y'))."""
    pred: str
    args: Tuple[Any, ...]

    def __str__(self) -> str:
        arg_strs = []
        for a in self.args:
            if isinstance(a, tuple) and len(a) == 2 and all(isinstance(v, int) for v in a):
                arg_strs.append(f"({a[0]},{a[1]})")
            else:
                arg_strs.append(str(a))
        return f"{self.pred}({', '.join(arg_strs)})"


@dataclass(frozen=True)
class HornRule:
    """Implicational Horn clause: head <= body[0] & body[1] & ..."""
    head: Atom
    body: Tuple[Atom, ...]
    name: str

    def __str__(self) -> str:
        rhs = " & ".join(str(b) for b in self.body)
        return f"[{self.name}] {self.head} <= {rhs}"


# ----------------------------------------------------------------------
# Unification & Substitution (with Occurs Check)
# ----------------------------------------------------------------------

def is_variable(x: Any) -> bool:
    """
    A FOL variable is a lowercase identifier string (e.g. 'x', 'y', 'a', '?x').
    Ground constants are (r, c) tuples, ints, or uppercase/prefixed strings.
    """
    if not isinstance(x, str) or not x:
        return False
    if x.startswith("?"):
        return True
    return x[0].islower() and all(ch.isalnum() or ch == "_" for ch in x)


def substitute(theta: Dict[str, Any], expr: Any) -> Any:
    """Apply substitution mapping theta recursively to an Atom, tuple, list, or variable."""
    if isinstance(expr, Atom):
        return Atom(expr.pred, tuple(substitute(theta, a) for a in expr.args))
    if is_variable(expr):
        seen: Set[str] = set()
        cur = expr
        while is_variable(cur) and cur in theta and cur not in seen:
            seen.add(cur)
            cur = theta[cur]
        if cur != expr and (isinstance(cur, (Atom, tuple, list)) or is_variable(cur)):
            return substitute(theta, cur)
        return cur
    if isinstance(expr, tuple):
        return tuple(substitute(theta, e) for e in expr)
    if isinstance(expr, list):
        return [substitute(theta, e) for e in expr]
    return expr


def occurs_check(var: str, x: Any, subst: Dict[str, Any]) -> bool:
    """Return True if variable `var` occurs anywhere inside `x` under `subst`."""
    if var == x:
        return True
    if is_variable(x) and x in subst:
        return occurs_check(var, subst[x], subst)
    if isinstance(x, Atom):
        return any(occurs_check(var, a, subst) for a in x.args)
    if isinstance(x, (tuple, list)):
        return any(occurs_check(var, e, subst) for e in x)
    return False


def unify_var(var: str, x: Any, subst: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if var in subst:
        return unify(subst[var], x, subst)
    if is_variable(x) and x in subst:
        return unify(var, subst[x], subst)
    if occurs_check(var, x, subst):
        return None
    new_subst = dict(subst)
    new_subst[var] = x
    return new_subst


def unify(x: Any, y: Any, subst: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """
    Standard Robinson unification algorithm with occurs check.
    Returns a unified substitution dict or None if unification fails.
    """
    if subst is None:
        subst = {}
    if x == y:
        return subst
    if is_variable(x):
        return unify_var(x, y, subst)
    if is_variable(y):
        return unify_var(y, x, subst)
    if isinstance(x, Atom) and isinstance(y, Atom):
        if x.pred != y.pred or len(x.args) != len(y.args):
            return None
        return unify(x.args, y.args, subst)
    if isinstance(x, (tuple, list)) and isinstance(y, (tuple, list)):
        if len(x) != len(y):
            return None
        cur = subst
        for xi, yi in zip(x, y):
            cur = unify(xi, yi, cur)
            if cur is None:
                return None
        return cur
    return None


def _collect_vars(expr: Any, out: Set[str]) -> None:
    if is_variable(expr):
        out.add(expr)
    elif isinstance(expr, Atom):
        for a in expr.args:
            _collect_vars(a, out)
    elif isinstance(expr, (tuple, list)):
        for e in expr:
            _collect_vars(e, out)


def standardize_apart(rule: HornRule, counter: int) -> HornRule:
    """Rename all variables in `rule` with a unique suffix to avoid variable capture."""
    vs: Set[str] = set()
    _collect_vars(rule.head, vs)
    for b in rule.body:
        _collect_vars(b, vs)
    if not vs:
        return rule
    theta = {v: f"{v}_{counter}" for v in vs}
    return HornRule(
        head=substitute(theta, rule.head),
        body=tuple(substitute(theta, b) for b in rule.body),
        name=rule.name,
    )


# ----------------------------------------------------------------------
# FOL Knowledge Base, Forward Chaining & Backward Chaining
# ----------------------------------------------------------------------

class FOLKnowledgeBase:
    """
    First-Order Logic Horn-clause Knowledge Base for Operation DEAD DROP.
    """

    def __init__(self) -> None:
        self.rules: List[HornRule] = []
        self.static_facts: Set[Atom] = set()
        self.dynamic_facts: Set[Atom] = set()
        self.all_facts: Set[Atom] = set()
        self._by_pred: Dict[str, Set[Atom]] = defaultdict(set)
        self.provenance: Dict[Atom, Tuple[str, Tuple[Atom, ...]]] = {}
        self._std_counter: int = 0

        self._init_static_topology()
        self._init_rules()

    def tell_fact(self, atom: Atom, source: str = "Fact", premises: Tuple[Atom, ...] = ()) -> bool:
        """Add a ground fact to the KB. Returns True if newly added."""
        if atom in self.all_facts:
            return False
        self.all_facts.add(atom)
        self.dynamic_facts.add(atom)
        self._by_pred[atom.pred].add(atom)
        self.provenance[atom] = (source, premises)
        return True

    def _add_static_fact(self, atom: Atom) -> None:
        if atom not in self.all_facts:
            self.all_facts.add(atom)
            self.static_facts.add(atom)
            self._by_pred[atom.pred].add(atom)
            self.provenance[atom] = ("DomainTopology", ())

    def _init_static_topology(self) -> None:
        """Pre-populate static 8x8 spatial relations and guaranteed start facts."""
        self._add_static_fact(Atom("MissionPoint", (MP,)))
        for c in ((1, 1), (1, 2), (2, 1)):
            self._add_static_fact(Atom("StartClear", (c,)))
        self._add_static_fact(Atom("NoFileHere", (MP,)))

        for a in ALL_CELLS:
            nbrs = neighbours(a)
            for b in nbrs:
                self._add_static_fact(Atom("Adjacent", (a, b)))
            # Degree-indexed neighbor tuples for pure-FOL mine deduction
            k = len(nbrs)
            for target in nbrs:
                others = tuple(n for n in nbrs if n != target)
                if k == 2:
                    self._add_static_fact(Atom("Neighbor2", (a, target, others[0])))
                elif k == 3:
                    self._add_static_fact(Atom("Neighbor3", (a, target, others[0], others[1])))
                elif k == 4:
                    self._add_static_fact(
                        Atom("Neighbor4", (a, target, others[0], others[1], others[2]))
                    )

            for b in ALL_CELLS:
                d = manhattan(a, b)
                if d <= 2:
                    self._add_static_fact(Atom("Within2", (b, a)))
                if d != 1:
                    self._add_static_fact(Atom("NotDist1", (b, a)))
                if d != 2:
                    self._add_static_fact(Atom("NotDist2", (b, a)))

    def _init_rules(self) -> None:
        """Declare Horn-clause rules using FOL variables."""
        self.rules = [
            # Safety rules
            HornRule(
                Atom("Safe", ("x",)),
                (Atom("MissionPoint", ("x",)),),
                "FOL_StartMP",
            ),
            HornRule(
                Atom("Safe", ("x",)),
                (Atom("StartClear", ("x",)),),
                "FOL_StartClear",
            ),
            HornRule(
                Atom("Safe", ("x",)),
                (Atom("Visited", ("x",)), Atom("AliveAt", ("x",))),
                "FOL_VisitedSafe",
            ),
            HornRule(
                Atom("Safe", ("x",)),
                (Atom("Adjacent", ("x", "y")), Atom("Visited", ("y",)), Atom("NoTremor", ("y",))),
                "FOL_NoTremorSafe",
            ),
            HornRule(
                Atom("Safe", ("x",)),
                (Atom("FileAt", ("x",)),),
                "FOL_FileIsSafe",
            ),
            # File elimination rules
            HornRule(
                Atom("Eliminated", ("x",)),
                (Atom("Visited", ("y",)), Atom("NoSignal", ("y",)), Atom("Within2", ("x", "y"))),
                "FOL_NoSignalElim",
            ),
            HornRule(
                Atom("Eliminated", ("x",)),
                (Atom("Visited", ("y",)), Atom("StrongSignal", ("y",)), Atom("NotDist1", ("x", "y"))),
                "FOL_StrongSignalElim",
            ),
            HornRule(
                Atom("Eliminated", ("x",)),
                (Atom("Visited", ("y",)), Atom("WeakSignal", ("y",)), Atom("NotDist2", ("x", "y"))),
                "FOL_WeakSignalElim",
            ),
            HornRule(
                Atom("Eliminated", ("x",)),
                (Atom("Mine", ("x",)),),
                "FOL_MineElim",
            ),
            HornRule(
                Atom("Eliminated", ("x",)),
                (Atom("NoFileHere", ("x",)),),
                "FOL_NoFileElim",
            ),
            # Mine deduction rules (pure Horn clauses over degree 2/3/4 neighborhoods)
            HornRule(
                Atom("Mine", ("x",)),
                (
                    Atom("Visited", ("y",)),
                    Atom("Tremor", ("y",)),
                    Atom("Neighbor2", ("y", "x", "a")),
                    Atom("Safe", ("a",)),
                ),
                "FOL_MineElimDeg2",
            ),
            HornRule(
                Atom("Mine", ("x",)),
                (
                    Atom("Visited", ("y",)),
                    Atom("Tremor", ("y",)),
                    Atom("Neighbor3", ("y", "x", "a", "b")),
                    Atom("Safe", ("a",)),
                    Atom("Safe", ("b",)),
                ),
                "FOL_MineElimDeg3",
            ),
            HornRule(
                Atom("Mine", ("x",)),
                (
                    Atom("Visited", ("y",)),
                    Atom("Tremor", ("y",)),
                    Atom("Neighbor4", ("y", "x", "a", "b", "c")),
                    Atom("Safe", ("a",)),
                    Atom("Safe", ("b",)),
                    Atom("Safe", ("c",)),
                ),
                "FOL_MineElimDeg4",
            ),
            # File uniqueness deduction (when KB narrows candidates to 1 cell)
            HornRule(
                Atom("FileAt", ("x",)),
                (Atom("UniqueFileCandidate", ("x",)),),
                "FOL_UniqueFile",
            ),
            # Safe reachability and retrievability
            HornRule(
                Atom("ReachableSafe", ("x",)),
                (Atom("MissionPoint", ("x",)),),
                "FOL_ReachMP",
            ),
            HornRule(
                Atom("ReachableSafe", ("x",)),
                (Atom("ReachableSafe", ("y",)), Atom("Adjacent", ("x", "y")), Atom("Safe", ("x",))),
                "FOL_ReachStep",
            ),
            HornRule(
                Atom("Retrievable", ("x",)),
                (Atom("HasFile", ()), Atom("At", ("x",)), Atom("ReachableSafe", ("x",))),
                "FOL_Retrievable",
            ),
            HornRule(
                Atom("SafeToVisit", ("x",)),
                (Atom("Safe", ("x",)), Atom("ReachableSafe", ("x",))),
                "FOL_SafeToVisit",
            ),
        ]

    def tell_percept(self, percept: dict, unique_file_cell: Optional[Cell] = None) -> List[Atom]:
        """Assert percept ground predicates into the FOL KB."""
        pos: Cell = tuple(percept["pos"])
        tremor: bool = bool(percept["tremor"])
        signal: str = str(percept["signal"])
        has_file: bool = bool(percept["has_file"])
        alive: bool = bool(percept["agent_alive"])

        new_atoms: List[Atom] = []
        # Update current agent position fact (replace previous At)
        for old_at in list(self._by_pred.get("At", ())):
            self.all_facts.discard(old_at)
            self.dynamic_facts.discard(old_at)
            self._by_pred["At"].discard(old_at)
        at_atom = Atom("At", (pos,))
        self.tell_fact(at_atom, "Percept")

        if not alive:
            m_atom = Atom("Mine", (pos,))
            if self.tell_fact(m_atom, "Percept_MineHit"):
                new_atoms.append(m_atom)
            return new_atoms

        for atom in (
            Atom("Visited", (pos,)),
            Atom("AliveAt", (pos,)),
            Atom("Tremor" if tremor else "NoTremor", (pos,)),
        ):
            if self.tell_fact(atom, "Percept"):
                new_atoms.append(atom)

        if has_file:
            hf = Atom("HasFile", ())
            if self.tell_fact(hf, "Percept"):
                new_atoms.append(hf)
            if percept.get("last_result") == "FOUND_FILE":
                fa = Atom("FileAt", (pos,))
                if self.tell_fact(fa, "Percept_FoundFile"):
                    new_atoms.append(fa)
        else:
            nf = Atom("NoFileHere", (pos,))
            if self.tell_fact(nf, "Percept"):
                new_atoms.append(nf)
            sig_pred = {
                "STRONG": "StrongSignal",
                "WEAK": "WeakSignal",
                "NONE": "NoSignal",
            }.get(signal)
            if sig_pred:
                sa = Atom(sig_pred, (pos,))
                if self.tell_fact(sa, "Percept"):
                    new_atoms.append(sa)

        if unique_file_cell is not None:
            uf = Atom("UniqueFileCandidate", (unique_file_cell,))
            if self.tell_fact(uf, "SignalIntersection"):
                new_atoms.append(uf)

        return new_atoms

    def sync_entailed_facts(
        self,
        propositional_safe: Iterable[Cell],
        propositional_mines: Iterable[Cell],
        unique_file_cell: Optional[Cell],
    ) -> None:
        """Bridge non-Horn propositional DPLL deductions (e.g. coupled tremors) into FOL facts."""
        for c in propositional_safe:
            self.tell_fact(Atom("Safe", (c,)), "PropDPLL")
        for c in propositional_mines:
            self.tell_fact(Atom("Mine", (c,)), "PropDPLL")
        if unique_file_cell is not None:
            self.tell_fact(Atom("UniqueFileCandidate", (unique_file_cell,)), "PropSignalIntersection")

    # ------------------------------------------------------------------
    # Forward Chaining (Semi-Naive with Unification)
    # ------------------------------------------------------------------

    def _match_body(
        self,
        body: Tuple[Atom, ...],
        idx: int,
        subst: Dict[str, Any],
        matched_premises: List[Atom],
    ) -> List[Tuple[Dict[str, Any], Tuple[Atom, ...]]]:
        """Recursively unify rule body atoms against indexed KB facts."""
        if idx == len(body):
            return [(subst, tuple(matched_premises))]

        goal_atom = substitute(subst, body[idx])
        candidates = self._candidate_facts(goal_atom)
        solutions: List[Tuple[Dict[str, Any], Tuple[Atom, ...]]] = []

        for fact in candidates:
            new_subst = unify(goal_atom, fact, subst)
            if new_subst is not None:
                matched_premises.append(fact)
                solutions.extend(self._match_body(body, idx + 1, new_subst, matched_premises))
                matched_premises.pop()
        return solutions

    def _candidate_facts(self, pattern: Atom) -> Iterable[Atom]:
        """Fast predicate + ground first-arg filtering before unification."""
        facts = self._by_pred.get(pattern.pred, ())
        if not facts:
            return ()
        if pattern.args and not is_variable(pattern.args[0]):
            a0 = pattern.args[0]
            return [f for f in facts if len(f.args) > 0 and f.args[0] == a0]
        return list(facts)

    def forward_chain(self, extra_facts: Optional[Iterable[Atom]] = None) -> List[Atom]:
        """
        Apply Horn rules forward to a fixpoint using unification & substitution.
        Returns newly derived ground atoms in derivation order.
        """
        if extra_facts:
            for f in extra_facts:
                self.tell_fact(f, "ExternalFact")

        newly_derived: List[Atom] = []
        changed = True
        while changed:
            changed = False
            for rule in self.rules:
                matches = self._match_body(rule.body, 0, {}, [])
                for theta, premises in matches:
                    inferred: Atom = substitute(theta, rule.head)
                    if inferred not in self.all_facts:
                        self.all_facts.add(inferred)
                        self.dynamic_facts.add(inferred)
                        self._by_pred[inferred.pred].add(inferred)
                        self.provenance[inferred] = (rule.name, premises)
                        newly_derived.append(inferred)
                        changed = True
        return newly_derived

    # ------------------------------------------------------------------
    # Backward Chaining (SLD Resolution with Cycle Detection)
    # ------------------------------------------------------------------

    def backward_chain(
        self, goal: Atom, max_depth: int = 16
    ) -> Tuple[bool, List[str]]:
        """
        Prove `goal` via top-down backward chaining with unification.
        Returns (proven: bool, proof_tree: list[str]).
        """
        memo_fail: Set[Tuple[Atom, int]] = set()

        def bc_or(
            g: Atom,
            subst: Dict[str, Any],
            depth: int,
            visiting: Set[Atom],
        ) -> Optional[Tuple[Dict[str, Any], List[str]]]:
            g_sub = substitute(subst, g)
            if g_sub in visiting or depth > max_depth:
                return None

            # 1. Check direct fact match
            for fact in self._candidate_facts(g_sub):
                theta = unify(g_sub, fact, subst)
                if theta is not None:
                    src, _ = self.provenance.get(fact, ("Fact", ()))
                    return theta, [f"{'  ' * depth}FACT {fact} [{src}]"]

            if (g_sub, depth) in memo_fail:
                return None

            # 2. Try matching Horn rules
            new_visiting = visiting | {g_sub}
            for rule in self.rules:
                if rule.head.pred != g_sub.pred or len(rule.head.args) != len(g_sub.args):
                    continue
                self._std_counter += 1
                s_rule = standardize_apart(rule, self._std_counter)
                theta_head = unify(s_rule.head, g_sub, subst)
                if theta_head is None:
                    continue
                res = bc_and(s_rule.body, 0, theta_head, depth + 1, new_visiting)
                if res is not None:
                    theta_final, sub_lines = res
                    concl = substitute(theta_final, g_sub)
                    header = f"{'  ' * depth}PROVE {concl} via [{rule.name}]"
                    return theta_final, [header] + sub_lines

            memo_fail.add((g_sub, depth))
            return None

        def bc_and(
            goals: Tuple[Atom, ...],
            idx: int,
            subst: Dict[str, Any],
            depth: int,
            visiting: Set[Atom],
        ) -> Optional[Tuple[Dict[str, Any], List[str]]]:
            if idx == len(goals):
                return subst, []
            res_first = bc_or(goals[idx], subst, depth, visiting)
            if res_first is None:
                return None
            theta1, lines1 = res_first
            res_rest = bc_and(goals, idx + 1, theta1, depth, visiting)
            if res_rest is None:
                return None
            theta2, lines2 = res_rest
            return theta2, lines1 + lines2

        res = bc_or(goal, {}, 0, set())
        if res is None:
            return False, []
        return True, res[1]

    def get_derivation_chain(self, atom: Atom, max_items: int = 12) -> List[str]:
        """Format the forward-chaining provenance tree for a derived atom."""
        lines: List[str] = []
        seen: Set[Atom] = set()

        def dfs(a: Atom, indent: int) -> None:
            if len(lines) >= max_items or a in seen:
                return
            seen.add(a)
            src, premises = self.provenance.get(a, ("Unknown", ()))
            pad = "  " * indent
            if not premises:
                lines.append(f"{pad}{a} [{src}]")
            else:
                prem_str = ", ".join(str(p) for p in premises)
                lines.append(f"{pad}{a} <= {prem_str} [{src}]")
                for p in premises:
                    if p.pred not in ("Adjacent", "Within2", "NotDist1", "NotDist2", "Neighbor2", "Neighbor3", "Neighbor4"):
                        dfs(p, indent + 1)

        dfs(atom, 0)
        return lines

    def query_facts(self, pred: str) -> Set[Atom]:
        return set(self._by_pred.get(pred, ()))


# ----------------------------------------------------------------------
# Standalone module functions matching prompt API signatures
# ----------------------------------------------------------------------

def forward_chain(kb: FOLKnowledgeBase, facts: Optional[Iterable[Atom]] = None) -> List[Atom]:
    return kb.forward_chain(facts)


def backward_chain(kb: FOLKnowledgeBase, goal: Atom, max_depth: int = 16) -> Tuple[bool, List[str]]:
    return kb.backward_chain(goal, max_depth=max_depth)


class ResolutionProofGenerator:
    """
    Formats non-trivial FOL chaining and Propositional Resolution Refutation
    proofs cleanly for trace.log.
    """

    @staticmethod
    def format_fol_proof(title: str, goal: Atom, kb: FOLKnowledgeBase) -> str:
        chain = kb.get_derivation_chain(goal)
        if not chain:
            ok, tree = kb.backward_chain(goal)
            chain = tree if ok else [f"{goal} (not proven)"]
        lines = [f"PROOF ({title}): {goal}"]
        lines.extend(f"  | {line}" for line in chain)
        return "\n".join(lines)

    @staticmethod
    def format_prop_resolution(
        title: str,
        prop_kb: Any,
        var_type: str,
        cell: Cell,
        truth_value: bool,
    ) -> str:
        ok, steps = prop_kb.prove_by_resolution(var_type, cell, truth_value)
        if not ok:
            return f"PROOF ({title}): DPLL Model-Check Entailment for {var_type}{cell}={truth_value}"
        lines = [f"RESOLUTION PROOF ({title}): {var_type}{cell}={truth_value}"]
        lines.extend(f"  | {s}" for s in steps)
        return "\n".join(lines)
