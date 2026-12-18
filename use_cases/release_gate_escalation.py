"""Use Case 3: Cost-sensitive conflict-aware CI/CD release gate governance.

Combines automated verification checks over promote/canary_hold/rollback using
multi-round evidential debate, Dempster conflict mass, ignorance gating, and
leave-one-out dissent attribution to minimize expected operational outage cost.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import fsum
import random
from typing import Any

from fusion.masses import Mass, unit
from fusion.trust import Opinion, Update, debate

from ._baselines import (
    TIE_TOLERANCE,
    dempster_conflict_mass,
    highest_quality_probs,
    majority_vote_probs,
    quality_weighted_probs,
    safe_mass,
    unique_argmax_index,
    validate_choices,
    validate_finite_nonnegative,
    validate_id,
    validate_int,
    validate_non_empty_sequence,
    validate_panel,
    validate_trust,
)

SLUG = "release_gate_escalation"
TITLE = "Cost-Sensitive Conflict-Aware Release Gate Governance"
SUMMARY = (
    "Gates CI/CD release promotion across promote, canary_hold, and rollback using "
    "multi-round debate, conflict/ignorance thresholds, and high-quality dissent vetoes."
)

RELEASE_ACTIONS: tuple[str, ...] = ("promote", "canary_hold", "rollback")
MANUAL_REVIEW_ACTION = "manual_review"

# Operational cost matrix: cost[true_state][taken_action].
DEFAULT_COST_MATRIX: dict[str, dict[str, float]] = {
    "promote": {
        "promote": 0.0,
        "manual_review": 1.0,
        "canary_hold": 2.0,
        "rollback": 3.5,
    },
    "canary_hold": {
        "promote": 6.0,
        "manual_review": 1.0,
        "canary_hold": 0.0,
        "rollback": 2.5,
    },
    "rollback": {
        "promote": 12.0,
        "manual_review": 1.0,
        "canary_hold": 4.5,
        "rollback": 0.0,
    },
}


@dataclass(frozen=True)
class ReleaseCandidate:
    """Single release governance decision problem with verification agents."""

    release_id: str
    scenario: str
    true_outcome: str
    panel: dict[str, Opinion]


def _validate_cost_matrix(
    cost_matrix: Mapping[str, Mapping[str, float]] | None,
    actions: Sequence[str],
) -> dict[str, dict[str, float]]:
    source = DEFAULT_COST_MATRIX if cost_matrix is None else cost_matrix
    if not isinstance(source, Mapping):
        raise ValueError("cost_matrix must be a nested mapping")
    valid_taken = (*actions, MANUAL_REVIEW_ACTION)
    validated: dict[str, dict[str, float]] = {}
    for truth in actions:
        if truth not in source or not isinstance(source[truth], Mapping):
            raise ValueError(f"cost_matrix missing row for {truth!r}")
        row: dict[str, float] = {}
        for taken in valid_taken:
            if taken not in source[truth]:
                raise ValueError(f"cost_matrix[{truth!r}] missing cost for action {taken!r}")
            row[taken] = validate_finite_nonnegative(
                source[truth][taken], f"cost_matrix[{truth!r}][{taken!r}]"
            )
        validated[truth] = row
    return validated


def _find_blocking_dissenters(
    panel: Mapping[str, Opinion],
    updates: Mapping[str, Update],
    leading_index: int,
    dissent_quality_threshold: float,
) -> list[str]:
    """Identify high-quality verifiers raising active entropy-increasing dissent against promotion.

    An agent counts as a blocking dissenter when its quality meets the threshold,
    its leave-one-out information gain is strictly negative (increasing joint
    uncertainty), and it places strictly higher singleton mass on at least one
    non-leading alternative (including split-mass dissent such as (0, 0.3, 0.3)).
    """
    blockers: list[str] = []
    for name in sorted(updates):
        row = updates[name]
        if row.quality < dissent_quality_threshold:
            continue
        if row.gain_bits >= -TIE_TOLERANCE:
            continue
        singletons = panel[name].mass.singletons
        max_alt = max(m for i, m in enumerate(singletons) if i != leading_index)
        if max_alt > singletons[leading_index] + TIE_TOLERANCE:
            blockers.append(name)
    return blockers


def evaluate_release_candidate(
    panel: Mapping[str, Opinion],
    *,
    actions: Sequence[str] = RELEASE_ACTIONS,
    rounds: int = 3,
    initial_trust: Mapping[str, float] | None = None,
    max_ignorance: float = 0.35,
    max_conflict: float = 0.70,
    min_confidence: float = 0.60,
    dissent_quality_threshold: float = 0.80,
) -> dict[str, Any]:
    """Evaluate a release candidate through multi-round evidential gating."""
    clean_actions = validate_choices(actions)
    if "promote" not in clean_actions:
        raise ValueError("actions must include 'promote'")
    size = len(clean_actions)
    clean_panel = validate_panel(panel, size)
    clean_rounds = validate_int(rounds, "rounds", minimum=1)
    max_ign = unit(max_ignorance)
    max_conf = unit(max_conflict)
    min_conf = unit(min_confidence)
    dissent_q = unit(dissent_quality_threshold)
    trust = validate_trust(initial_trust, clean_panel.keys())

    joint = Mass((0.0,) * size)
    updates: dict[str, Update] = {}
    final_conflict = 0.0
    round_history: list[dict[str, Any]] = []

    for round_idx in range(1, clean_rounds + 1):
        calibrated = [
            clean_panel[name].mass.discount(trust[name], clean_panel[name].quality)
            for name in sorted(clean_panel)
        ]
        joint, updates = debate(clean_panel, trust)
        final_conflict = dempster_conflict_mass(calibrated, size)
        probs = joint.probabilities()
        round_history.append(
            {
                "round": round_idx,
                "probabilities": {
                    label: round(p, 6) for label, p in zip(clean_actions, probs, strict=True)
                },
                "ignorance": round(joint.ignorance, 6),
                "conflict_mass": round(final_conflict, 6),
                "entropy_bits": round(joint.entropy(), 6),
                "trust": {name: round(updates[name].current, 6) for name in sorted(updates)},
            }
        )
        trust = {name: updates[name].current for name in sorted(updates)}

    probs = joint.probabilities()
    winner = unique_argmax_index(probs)
    leading_action = clean_actions[winner] if winner is not None else None
    # Promotion-blocking dissent applies exclusively when 'promote' leads.
    blocking_dissenters = (
        _find_blocking_dissenters(clean_panel, updates, winner, dissent_q)
        if winner is not None and leading_action == "promote"
        else []
    )

    if joint.ignorance > max_ign:
        decision = MANUAL_REVIEW_ACTION
        reason = "high_ignorance"
    elif final_conflict > max_conf:
        decision = MANUAL_REVIEW_ACTION
        reason = "high_conflict"
    elif leading_action == "promote" and blocking_dissenters:
        decision = MANUAL_REVIEW_ACTION
        reason = "high_quality_dissent"
    elif winner is None:
        decision = MANUAL_REVIEW_ACTION
        reason = "tie"
    elif probs[winner] < min_conf:
        decision = MANUAL_REVIEW_ACTION
        reason = "low_confidence"
    else:
        decision = clean_actions[winner]
        reason = "confident_gate_decision"

    # Counterfactual attribution ranked by leave-one-out entropy impact.
    attribution = [
        {
            "agent": name,
            "quality": round(updates[name].quality, 6),
            "gain_bits": round(updates[name].gain_bits, 6),
            "final_trust": round(updates[name].current, 6),
            "blocking_dissent": name in blocking_dissenters,
        }
        for name in sorted(updates, key=lambda n: (updates[n].gain_bits, n))
    ]

    def _baseline_decide(base_probs: Sequence[float]) -> str:
        idx = unique_argmax_index(base_probs)
        if idx is None or base_probs[idx] < min_conf:
            return MANUAL_REVIEW_ACTION
        return clean_actions[idx]

    maj_probs = majority_vote_probs(clean_panel, size)
    qwa_probs = quality_weighted_probs(clean_panel, size)
    hqa_probs = highest_quality_probs(clean_panel, size)

    baselines = {
        "majority_vote": {
            "decision": _baseline_decide(maj_probs),
            "probabilities": {
                label: round(p, 6) for label, p in zip(clean_actions, maj_probs, strict=True)
            },
        },
        "quality_weighted_average": {
            "decision": _baseline_decide(qwa_probs),
            "probabilities": {
                label: round(p, 6) for label, p in zip(clean_actions, qwa_probs, strict=True)
            },
        },
        "highest_quality_argmax": {
            "decision": _baseline_decide(hqa_probs),
            "probabilities": {
                label: round(p, 6) for label, p in zip(clean_actions, hqa_probs, strict=True)
            },
        },
    }

    return {
        "decision": decision,
        "reason": reason,
        "probabilities": {
            label: round(p, 6) for label, p in zip(clean_actions, probs, strict=True)
        },
        "ignorance": round(joint.ignorance, 6),
        "conflict_mass": round(final_conflict, 6),
        "entropy_bits": round(joint.entropy(), 6),
        "blocking_dissenters": blocking_dissenters,
        "attribution": attribution,
        "rounds": round_history,
        "baselines": baselines,
    }


def _tri_mass(promote: float, canary_hold: float, rollback: float) -> Mass:
    return safe_mass((promote, canary_hold, rollback))


def build_release_suite(seed: int = 42, *, scale: int = 1) -> list[ReleaseCandidate]:
    """Generate a balanced deterministic CI/CD release suite (18 candidates/block).

    Balances all three true outcomes per block: 5 promote, 6 canary_hold, and 7 rollback.
    """
    clean_seed = validate_int(seed, "seed")
    clean_scale = validate_int(scale, "scale", minimum=1)
    rng = random.Random(clean_seed)
    candidates: list[ReleaseCandidate] = []

    for block in range(clean_scale):
        # 1. Healthy releases (5 promote): 3 clean consensus + 2 mixed-evidence healthy builds.
        for i in range(3):
            panel = {
                "canary_latency_probe": Opinion(_tri_mass(round(rng.uniform(0.86, 0.92), 3), round(rng.uniform(0.02, 0.05), 3), 0.0), round(rng.uniform(0.88, 0.95), 3)),
                "shadow_replay_judge": Opinion(_tri_mass(round(rng.uniform(0.84, 0.90), 3), round(rng.uniform(0.02, 0.06), 3), 0.0), round(rng.uniform(0.85, 0.92), 3)),
                "static_sec_audit": Opinion(_tri_mass(round(rng.uniform(0.80, 0.86), 3), 0.0, 0.0), round(rng.uniform(0.82, 0.88), 3)),
            }
            candidates.append(
                ReleaseCandidate(
                    release_id=f"rel-b{block}-healthy-{i + 1}",
                    scenario="healthy_consensus",
                    true_outcome="promote",
                    panel=panel,
                )
            )

        for i in range(2):
            # Healthy release with noisy canary alert overridden by deep verifiers.
            panel = {
                "canary_latency_probe": Opinion(_tri_mass(round(rng.uniform(0.88, 0.93), 3), 0.0, 0.0), round(rng.uniform(0.90, 0.95), 3)),
                "shadow_replay_judge": Opinion(_tri_mass(round(rng.uniform(0.86, 0.91), 3), 0.0, 0.0), round(rng.uniform(0.88, 0.93), 3)),
                "error_budget_watch": Opinion(_tri_mass(round(rng.uniform(0.76, 0.82), 3), round(rng.uniform(0.05, 0.10), 3), 0.0), round(rng.uniform(0.80, 0.85), 3)),
                "flaky_smoke_rule": Opinion(_tri_mass(0.0, round(rng.uniform(0.55, 0.65), 3), 0.0), round(rng.uniform(0.42, 0.50), 3)),
            }
            candidates.append(
                ReleaseCandidate(
                    release_id=f"rel-b{block}-healthy-mixed-{i + 1}",
                    scenario="healthy_with_noisy_canary",
                    true_outcome="promote",
                    panel=panel,
                )
            )

        # 2. Staged canary holds (5 canary_hold resolved directly to canary_hold):
        # 3 partial-degradation dissent cases (shallow checks push promote; deep telemetry demands canary_hold)
        for i in range(3):
            panel = {
                "lint_check": Opinion(_tri_mass(round(rng.uniform(0.80, 0.86), 3), round(rng.uniform(0.03, 0.06), 3), 0.0), round(rng.uniform(0.56, 0.62), 3)),
                "unit_cache": Opinion(_tri_mass(round(rng.uniform(0.80, 0.86), 3), round(rng.uniform(0.03, 0.06), 3), 0.0), round(rng.uniform(0.56, 0.62), 3)),
                "synthetic_smoke": Opinion(_tri_mass(round(rng.uniform(0.78, 0.84), 3), round(rng.uniform(0.04, 0.08), 3), 0.0), round(rng.uniform(0.55, 0.61), 3)),
                "canary_latency_probe": Opinion(_tri_mass(0.0, round(rng.uniform(0.88, 0.94), 3), round(rng.uniform(0.02, 0.05), 3)), round(rng.uniform(0.90, 0.96), 3)),
                "error_budget_watch": Opinion(_tri_mass(0.0, round(rng.uniform(0.78, 0.84), 3), round(rng.uniform(0.04, 0.08), 3)), round(rng.uniform(0.84, 0.89), 3)),
            }
            candidates.append(
                ReleaseCandidate(
                    release_id=f"rel-b{block}-canary-dissent-{i + 1}",
                    scenario="staged_canary_degradation",
                    true_outcome="canary_hold",
                    panel=panel,
                )
            )

        # 2 canary_hold cases where top-quality static scanner leans promote while two runtime monitors corroborate canary_hold
        for i in range(2):
            panel = {
                "static_sec_audit": Opinion(_tri_mass(round(rng.uniform(0.56, 0.62), 3), round(rng.uniform(0.06, 0.10), 3), 0.0), round(rng.uniform(0.95, 0.98), 3)),
                "canary_latency_probe": Opinion(_tri_mass(0.0, round(rng.uniform(0.84, 0.90), 3), round(rng.uniform(0.03, 0.06), 3)), round(rng.uniform(0.85, 0.90), 3)),
                "shadow_replay_judge": Opinion(_tri_mass(0.0, round(rng.uniform(0.82, 0.88), 3), round(rng.uniform(0.03, 0.06), 3)), round(rng.uniform(0.83, 0.88), 3)),
                "error_budget_watch": Opinion(_tri_mass(0.0, round(rng.uniform(0.74, 0.80), 3), 0.0), round(rng.uniform(0.76, 0.81), 3)),
            }
            candidates.append(
                ReleaseCandidate(
                    release_id=f"rel-b{block}-canary-corrob-{i + 1}",
                    scenario="corroborated_canary_hold",
                    true_outcome="canary_hold",
                    panel=panel,
                )
            )

        # 3. Severe regressions resolved directly to rollback (4 rollback):
        # 2 hidden regressions (4 shallow promote checks vs 1 deep rollback probe)
        for i in range(2):
            panel = {
                "lint_check": Opinion(_tri_mass(round(rng.uniform(0.82, 0.88), 3), round(rng.uniform(0.02, 0.04), 3), 0.0), round(rng.uniform(0.57, 0.63), 3)),
                "unit_cache": Opinion(_tri_mass(round(rng.uniform(0.82, 0.88), 3), 0.0, 0.0), round(rng.uniform(0.57, 0.63), 3)),
                "synthetic_smoke": Opinion(_tri_mass(round(rng.uniform(0.80, 0.86), 3), round(rng.uniform(0.02, 0.05), 3), 0.0), round(rng.uniform(0.56, 0.62), 3)),
                "build_heuristic": Opinion(_tri_mass(round(rng.uniform(0.80, 0.86), 3), 0.0, 0.0), round(rng.uniform(0.56, 0.62), 3)),
                "canary_latency_probe": Opinion(_tri_mass(0.0, 0.0, round(rng.uniform(0.92, 0.96), 3)), round(rng.uniform(0.93, 0.98), 3)),
            }
            candidates.append(
                ReleaseCandidate(
                    release_id=f"rel-b{block}-hidden-reg-{i + 1}",
                    scenario="hidden_regression_dissent",
                    true_outcome="rollback",
                    panel=panel,
                )
            )

        # 2 corroborated regressions (top-quality static check leans promote vs 3 runtime monitors calling rollback)
        for i in range(2):
            panel = {
                "static_sec_audit": Opinion(_tri_mass(round(rng.uniform(0.56, 0.62), 3), 0.0, round(rng.uniform(0.04, 0.08), 3)), round(rng.uniform(0.95, 0.98), 3)),
                "canary_latency_probe": Opinion(_tri_mass(0.0, round(rng.uniform(0.03, 0.06), 3), round(rng.uniform(0.85, 0.90), 3)), round(rng.uniform(0.85, 0.90), 3)),
                "shadow_replay_judge": Opinion(_tri_mass(0.0, round(rng.uniform(0.03, 0.06), 3), round(rng.uniform(0.83, 0.89), 3)), round(rng.uniform(0.83, 0.88), 3)),
                "error_budget_watch": Opinion(_tri_mass(0.0, round(rng.uniform(0.04, 0.08), 3), round(rng.uniform(0.75, 0.81), 3)), round(rng.uniform(0.77, 0.82), 3)),
            }
            candidates.append(
                ReleaseCandidate(
                    release_id=f"rel-b{block}-corrob-reg-{i + 1}",
                    scenario="corroborated_regression",
                    true_outcome="rollback",
                    panel=panel,
                )
            )

        # 4. Safe manual_review escalations (4 cases: 1 weak coverage, 1 high conflict, 2 dissent vetoes):
        candidates.append(
            ReleaseCandidate(
                release_id=f"rel-b{block}-weakcov-1",
                scenario="weak_coverage_risk",
                true_outcome="rollback",
                panel={
                    "lint_check": Opinion(_tri_mass(round(rng.uniform(0.72, 0.78), 3), 0.0, 0.0), round(rng.uniform(0.26, 0.34), 3)),
                    "unit_cache": Opinion(_tri_mass(round(rng.uniform(0.70, 0.76), 3), 0.0, 0.0), round(rng.uniform(0.25, 0.33), 3)),
                    "synthetic_smoke": Opinion(_tri_mass(round(rng.uniform(0.70, 0.76), 3), 0.0, 0.0), round(rng.uniform(0.25, 0.33), 3)),
                },
            )
        )

        candidates.append(
            ReleaseCandidate(
                release_id=f"rel-b{block}-conflict-1",
                scenario="high_conflict_risk",
                true_outcome="rollback",
                panel={
                    "canary_latency_probe": Opinion(_tri_mass(round(rng.uniform(0.93, 0.96), 3), 0.0, 0.0), round(rng.uniform(0.91, 0.94), 3)),
                    "shadow_replay_judge": Opinion(_tri_mass(0.0, 0.0, round(rng.uniform(0.93, 0.96), 3)), round(rng.uniform(0.89, 0.91), 3)),
                },
            )
        )

        # Single-alternative high-quality security veto against promote (true=rollback).
        candidates.append(
            ReleaseCandidate(
                release_id=f"rel-b{block}-dissent-veto-1",
                scenario="high_quality_dissent_veto",
                true_outcome="rollback",
                panel={
                    "canary_latency_probe": Opinion(_tri_mass(round(rng.uniform(0.84, 0.88), 3), 0.0, 0.0), round(rng.uniform(0.86, 0.90), 3)),
                    "shadow_replay_judge": Opinion(_tri_mass(round(rng.uniform(0.82, 0.86), 3), 0.0, 0.0), round(rng.uniform(0.84, 0.88), 3)),
                    "security_audit": Opinion(_tri_mass(0.0, 0.0, round(rng.uniform(0.58, 0.64), 3)), round(rng.uniform(0.82, 0.85), 3)),
                },
            )
        )

        # Split-mass high-quality dissent across canary_hold/rollback against promote (true=canary_hold).
        split_m = round(rng.uniform(0.28, 0.32), 3)
        candidates.append(
            ReleaseCandidate(
                release_id=f"rel-b{block}-dissent-split-1",
                scenario="split_mass_dissent_veto",
                true_outcome="canary_hold",
                panel={
                    "canary_latency_probe": Opinion(_tri_mass(round(rng.uniform(0.84, 0.88), 3), 0.0, 0.0), round(rng.uniform(0.86, 0.90), 3)),
                    "shadow_replay_judge": Opinion(_tri_mass(round(rng.uniform(0.82, 0.86), 3), 0.0, 0.0), round(rng.uniform(0.84, 0.88), 3)),
                    "security_audit": Opinion(_tri_mass(0.0, split_m, split_m), round(rng.uniform(0.83, 0.86), 3)),
                },
            )
        )

    return candidates


def evaluate_release_suite(
    candidates: Sequence[ReleaseCandidate],
    *,
    rounds: int = 3,
    max_ignorance: float = 0.35,
    max_conflict: float = 0.70,
    min_confidence: float = 0.60,
    dissent_quality_threshold: float = 0.80,
    cost_matrix: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """Evaluate expected operational cost and safety across a suite of release candidates."""
    validate_non_empty_sequence(candidates, "candidates")
    costs = _validate_cost_matrix(cost_matrix, RELEASE_ACTIONS)

    seen_ids: set[str] = set()
    for cand in candidates:
        if not isinstance(cand, ReleaseCandidate):
            raise ValueError("each entry must be a ReleaseCandidate")
        rid = validate_id(cand.release_id, "release_id")
        if rid in seen_ids:
            raise ValueError(f"duplicate release_id: {rid!r}")
        seen_ids.add(rid)
        if not isinstance(cand.true_outcome, str) or cand.true_outcome not in RELEASE_ACTIONS:
            raise ValueError(f"invalid true_outcome: {cand.true_outcome!r}")

    methods = (
        "evidential_gate",
        "always_manual_review",
        "always_rollback",
        "always_canary_hold",
        "always_promote",
        "majority_vote",
        "quality_weighted_average",
        "highest_quality_argmax",
    )
    total_cost = {m: 0.0 for m in methods}
    catastrophic_promotes = {m: 0 for m in methods}
    manual_reviews = {m: 0 for m in methods}
    exact_matches = {m: 0 for m in methods}
    decision_counts: dict[str, int] = {a: 0 for a in (*RELEASE_ACTIONS, MANUAL_REVIEW_ACTION)}
    reports: list[dict[str, Any]] = []

    for cand in candidates:
        result = evaluate_release_candidate(
            cand.panel,
            rounds=rounds,
            max_ignorance=max_ignorance,
            max_conflict=max_conflict,
            min_confidence=min_confidence,
            dissent_quality_threshold=dissent_quality_threshold,
        )
        decision_counts[result["decision"]] = decision_counts.get(result["decision"], 0) + 1
        decisions = {
            "evidential_gate": result["decision"],
            "always_manual_review": MANUAL_REVIEW_ACTION,
            "always_rollback": "rollback",
            "always_canary_hold": "canary_hold",
            "always_promote": "promote",
            "majority_vote": result["baselines"]["majority_vote"]["decision"],
            "quality_weighted_average": result["baselines"]["quality_weighted_average"]["decision"],
            "highest_quality_argmax": result["baselines"]["highest_quality_argmax"]["decision"],
        }
        for method in methods:
            taken = decisions[method]
            total_cost[method] = fsum((total_cost[method], costs[cand.true_outcome][taken]))
            if cand.true_outcome == "rollback" and taken == "promote":
                catastrophic_promotes[method] += 1
            if taken == MANUAL_REVIEW_ACTION:
                manual_reviews[method] += 1
            if taken == cand.true_outcome:
                exact_matches[method] += 1

        reports.append(
            {
                "release_id": cand.release_id,
                "scenario": cand.scenario,
                "true_outcome": cand.true_outcome,
                "evidential_decision": result["decision"],
                "reason": result["reason"],
                "ignorance": result["ignorance"],
                "conflict_mass": result["conflict_mass"],
                "blocking_dissenters": result["blocking_dissenters"],
                "baseline_decisions": {
                    k: decisions[k]
                    for k in (
                        "always_manual_review",
                        "always_rollback",
                        "majority_vote",
                        "quality_weighted_average",
                        "highest_quality_argmax",
                    )
                },
            }
        )

    n = len(candidates)
    mean_cost = {m: round(total_cost[m] / n, 4) for m in methods}
    rounded_total_cost = {m: round(total_cost[m], 4) for m in methods}
    best_baseline_cost = min(
        rounded_total_cost[m] for m in methods if m != "evidential_gate"
    )
    cost_reduction_pct = (
        round(100.0 * (best_baseline_cost - rounded_total_cost["evidential_gate"]) / best_baseline_cost, 2)
        if best_baseline_cost > 0.0
        else 0.0
    )

    metrics = {
        "releases_evaluated": n,
        "evidential_total_cost": rounded_total_cost["evidential_gate"],
        "evidential_mean_cost": mean_cost["evidential_gate"],
        "always_manual_review_total_cost": rounded_total_cost["always_manual_review"],
        "always_rollback_total_cost": rounded_total_cost["always_rollback"],
        "always_canary_hold_total_cost": rounded_total_cost["always_canary_hold"],
        "always_promote_total_cost": rounded_total_cost["always_promote"],
        "majority_vote_total_cost": rounded_total_cost["majority_vote"],
        "quality_weighted_total_cost": rounded_total_cost["quality_weighted_average"],
        "highest_quality_total_cost": rounded_total_cost["highest_quality_argmax"],
        "cost_reduction_vs_best_baseline_pct": cost_reduction_pct,
        "evidential_catastrophic_promotes": catastrophic_promotes["evidential_gate"],
        "best_automated_baseline_catastrophic_promotes": min(
            catastrophic_promotes["majority_vote"],
            catastrophic_promotes["quality_weighted_average"],
            catastrophic_promotes["highest_quality_argmax"],
        ),
        "evidential_escalation_rate": round(manual_reviews["evidential_gate"] / n, 4),
    }

    return {
        "metrics": metrics,
        "total_cost": rounded_total_cost,
        "mean_cost": mean_cost,
        "catastrophic_promotes": catastrophic_promotes,
        "manual_reviews": manual_reviews,
        "exact_matches": exact_matches,
        "decision_counts": decision_counts,
        "releases": reports,
    }


def run_use_case(seed: int = 42, *, rounds: int = 3) -> dict[str, Any]:
    """Execute the default offline CI/CD release gate governance scenario."""
    candidates = build_release_suite(seed=seed, scale=1)
    evaluation = evaluate_release_suite(candidates, rounds=rounds)
    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": evaluation["metrics"],
        "result": {
            "seed": seed,
            "rounds": rounds,
            "decision_counts": evaluation["decision_counts"],
            "total_cost": evaluation["total_cost"],
            "mean_cost": evaluation["mean_cost"],
            "catastrophic_promotes": evaluation["catastrophic_promotes"],
            "manual_reviews": evaluation["manual_reviews"],
            "sample_releases": evaluation["releases"][:6],
        },
    }
