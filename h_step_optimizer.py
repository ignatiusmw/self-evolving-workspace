"""Fixed-API H-Step Harness Optimizer & Continual PAC-Learning Validation Gate.

Implements:
- Algorithm 1 (H-Step) from Self-HPO: Propose K candidates, evaluate on search set S_t,
  keep v_k > v_best, and refresh S_{t+1} via SelectHardTasks.
- Continual PAC-Learning Admission Gate (Eq. 9 from Self-Evolving Agent Harness):
  delta_hat + sqrt(2 * ln(K*T / delta) / m) + 2*eta < 0
- Per-group regression budget check (epsilon_{s,u}).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


@dataclass
class BenchmarkTask:
    task_id: str
    group: str  # e.g., "Academic", "Financial", "Technical"
    difficulty: float  # 0.0 to 1.0
    requires_budget_valve: bool = False
    requires_empty_guard: bool = False
    requires_contract_grounding: bool = False


@dataclass
class HarnessCandidate:
    candidate_id: str
    description: str
    budget_valve: bool
    empty_guard: bool
    contract_grounding: bool
    token_overhead: int
    search_score: float = 0.0
    fresh_val_delta: float = 0.0
    pac_upper_bound: float = 0.0
    admitted: bool = False
    rejection_reason: str = ""


def generate_sample_tasks(n_search: int = 30, n_fresh: int = 25, seed: int = 42) -> tuple[List[BenchmarkTask], List[BenchmarkTask]]:
    rng = random.Random(seed)
    groups = ["Academic", "Financial", "Technical"]

    def _make_task(idx: int, prefix: str) -> BenchmarkTask:
        return BenchmarkTask(
            task_id=f"{prefix}_{idx:03d}",
            group=groups[idx % len(groups)],
            difficulty=rng.uniform(0.2, 0.95),
            requires_budget_valve=rng.random() < 0.35,
            requires_empty_guard=rng.random() < 0.25,
            requires_contract_grounding=rng.random() < 0.45,
        )

    search_tasks = [_make_task(i, "S") for i in range(n_search)]
    fresh_tasks = [_make_task(i, "V") for i in range(n_fresh)]
    return search_tasks, fresh_tasks


def simulate_task_resolve(task: BenchmarkTask, cand: HarnessCandidate, rng: random.Random) -> float:
    """Deterministic-plus-noise simulator of task resolution (1.0 = pass, 0.0 = fail)."""
    base_prob = 0.68 - 0.35 * task.difficulty
    if task.requires_budget_valve and cand.budget_valve:
        base_prob += 0.16
    if task.requires_empty_guard and cand.empty_guard:
        base_prob += 0.14
    if task.requires_contract_grounding and cand.contract_grounding:
        base_prob += 0.20
    # Slight penalty for excessive prompt/token bloat
    if cand.token_overhead > 1500:
        base_prob -= 0.03
    prob = max(0.05, min(0.98, base_prob))
    return 1.0 if rng.random() < prob else 0.0


def evaluate_candidate(
    cand: HarnessCandidate,
    tasks: List[BenchmarkTask],
    seed: int = 100,
) -> tuple[float, List[BenchmarkTask]]:
    rng = random.Random(seed)
    scores = []
    hard_tasks = []
    for t in tasks:
        s = simulate_task_resolve(t, cand, rng)
        scores.append(s)
        if s == 0.0:
            hard_tasks.append(t)
    avg = sum(scores) / max(len(scores), 1)
    return avg, hard_tasks


def pac_admission_gate(
    incumbent: HarnessCandidate,
    candidate: HarnessCandidate,
    fresh_tasks: List[BenchmarkTask],
    K: int = 6,
    T: int = 4,
    delta: float = 0.05,
    eta: float = 0.01,
    max_group_regression: float = 0.05,
    seed: int = 999,
) -> tuple[bool, float, float, str]:
    """Evaluates candidate against incumbent on fresh validation tasks V_k.

    Loss l(H, z) = 1 - resolve(H, z) in {0, 1}.
    Delta_hat = mean(l(H', z) - l(H_prev, z)) in [-1, 1].
    Admit iff Delta_hat + sqrt(2 * ln(K*T / delta) / m) + 2*eta < 0
    AND per-group regression <= max_group_regression.
    """
    m = len(fresh_tasks)
    if m == 0:
        return False, 0.0, 0.0, "Empty fresh validation set V_k."

    rng_inc = random.Random(seed)
    rng_cand = random.Random(seed)

    paired_diffs = []
    group_inc: Dict[str, List[float]] = {}
    group_cand: Dict[str, List[float]] = {}

    for t in fresh_tasks:
        loss_inc = 1.0 - simulate_task_resolve(t, incumbent, rng_inc)
        loss_cand = 1.0 - simulate_task_resolve(t, candidate, rng_cand)
        paired_diffs.append(loss_cand - loss_inc)
        group_inc.setdefault(t.group, []).append(loss_inc)
        group_cand.setdefault(t.group, []).append(loss_cand)

    delta_hat = sum(paired_diffs) / m
    hoeffding_term = math.sqrt((2.0 * math.log((K * T) / delta)) / m)
    upper_bound = delta_hat + hoeffding_term + 2.0 * eta

    # Check per-group regression budget epsilon_{s,u}
    for grp in group_inc:
        grp_inc_loss = sum(group_inc[grp]) / len(group_inc[grp])
        grp_cand_loss = sum(group_cand[grp]) / len(group_cand[grp])
        if (grp_cand_loss - grp_inc_loss) > max_group_regression:
            return (
                False,
                delta_hat,
                upper_bound,
                f"Rejected: Group '{grp}' regressed by {(grp_cand_loss - grp_inc_loss)*100:.1f} pp (> {max_group_regression*100:.1f} pp cap).",
            )

    if upper_bound < 0.0:
        return True, delta_hat, upper_bound, "Admitted: Passed PAC-learning fresh validation gate V_k."
    return (
        False,
        delta_hat,
        upper_bound,
        f"Rejected: PAC upper bound {upper_bound:+.3f} >= 0 (gain {delta_hat:+.3f} did not clear noise/eta margin).",
    )


def run_h_step_cycle(
    incumbent: HarnessCandidate,
    search_tasks: List[BenchmarkTask],
    fresh_tasks: List[BenchmarkTask],
    K: int = 6,
    delta: float = 0.05,
    eta: float = 0.01,
) -> Dict[str, object]:
    """Runs one complete H-Step search + V_k validation gate + SelectHardTasks."""
    v_best, hard_tasks = evaluate_candidate(incumbent, search_tasks, seed=101)
    incumbent.search_score = v_best

    # Propose K=6 targeted candidates (simulating policy-as-harness-proposer)
    proposed_specs = [
        ("H_cand_1", "Add budget valve only", True, False, False, 150),
        ("H_cand_2", "Add empty-output guard only", False, True, False, 120),
        ("H_cand_3", "Add contract grounding only", False, False, True, 200),
        ("H_cand_4", "Add budget valve + contract grounding", True, False, True, 320),
        ("H_cand_5", "Add all 3 Self-HPO guards (lean)", True, True, True, 410),
        ("H_cand_6", "Bloated multi-rule prompt + all guards", True, True, True, 2400),
    ][:K]

    candidates: List[HarnessCandidate] = []
    best_search_cand = incumbent

    for cid, desc, bv, eg, cg, tok in proposed_specs:
        cand = HarnessCandidate(
            candidate_id=cid,
            description=desc,
            budget_valve=bv,
            empty_guard=eg,
            contract_grounding=cg,
            token_overhead=tok,
        )
        v_k, _ = evaluate_candidate(cand, search_tasks, seed=101)
        cand.search_score = v_k

        if v_k > v_best:
            admitted, d_hat, u_bound, reason = pac_admission_gate(
                incumbent=incumbent,
                candidate=cand,
                fresh_tasks=fresh_tasks,
                K=K,
                delta=delta,
                eta=eta,
            )
            cand.fresh_val_delta = d_hat
            cand.pac_upper_bound = u_bound
            cand.admitted = admitted
            cand.rejection_reason = reason
            if admitted and v_k > best_search_cand.search_score:
                best_search_cand = cand
        else:
            cand.admitted = False
            cand.rejection_reason = f"Pruned in H-Step: search score {v_k:.1%} <= incumbent {v_best:.1%}."

        candidates.append(cand)

    # Refresh hard tasks S_{t+1} under the winning harness
    _, next_hard_tasks = evaluate_candidate(best_search_cand, search_tasks, seed=101)

    return {
        "incumbent_score": v_best,
        "candidates": candidates,
        "winner": best_search_cand,
        "next_hard_tasks_count": len(next_hard_tasks),
        "next_hard_task_ids": [t.task_id for t in next_hard_tasks[:10]],
    }
