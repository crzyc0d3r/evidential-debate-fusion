"""Use Case 1: Multi-round production incident root-cause triage under uncertainty.

Combines heterogeneous monitoring alerts and direct diagnostic probes over four
mutually exclusive incident root causes using multi-round evidential debate,
comparing against unweighted majority voting, quality-weighted averaging, and
highest-quality single-agent selection.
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
    brier_score,
    dempster_conflict_mass,
    highest_quality_probs,
    majority_vote_probs,
    quality_weighted_probs,
    safe_mass,
    unique_argmax_index,
    validate_choices,
    validate_id,
    validate_int,
    validate_non_empty_sequence,
    validate_panel,
    validate_trust,
)

SLUG = "incident_root_cause_triage"
TITLE = "Multi-Round Production Incident Root-Cause Triage"
SUMMARY = (
    "Arbitrates correlated monitoring alerts against direct diagnostic probes "
    "over multi-round evidential debate with ignorance-gated human escalation."
)

DEFAULT_CHOICES: tuple[str, ...] = (
    "database_lock",
    "bad_deploy",
    "upstream_dns",
    "network_partition",
)
ESCALATE_ACTION = "escalate_human"


@dataclass(frozen=True)
class IncidentCase:
    """Single multi-agent production incident diagnosis problem."""

    incident_id: str
    regime: str
    choices: tuple[str, ...]
    panel: dict[str, Opinion]
    expected_action: str


def _decide_from_probs(
    probs: Sequence[float],
    choices: Sequence[str],
    *,
    min_confidence: float,
    ignorance: float = 0.0,
    max_ignorance: float = 1.0,
    conflict_mass: float = 0.0,
    max_conflict: float = 1.0,
) -> tuple[str, str]:
    """Map probabilities, ignorance mass, and Dempster conflict to a triage action."""
    if ignorance > max_ignorance:
        return ESCALATE_ACTION, "high_ignorance"
    if conflict_mass > max_conflict:
        return ESCALATE_ACTION, "high_conflict"
    winner = unique_argmax_index(probs)
    if winner is None:
        return ESCALATE_ACTION, "tie"
    if probs[winner] < min_confidence:
        return ESCALATE_ACTION, "low_confidence"
    return choices[winner], "confident_diagnosis"


def triage_incident(
    panel: Mapping[str, Opinion],
    choices: Sequence[str] = DEFAULT_CHOICES,
    *,
    rounds: int = 3,
    initial_trust: Mapping[str, float] | None = None,
    max_ignorance: float = 0.45,
    max_conflict: float = 0.70,
    min_confidence: float = 0.55,
) -> dict[str, Any]:
    """Run multi-round evidential debate to diagnose an incident or escalate safely."""
    clean_choices = validate_choices(choices)
    size = len(clean_choices)
    clean_panel = validate_panel(panel, size)
    clean_rounds = validate_int(rounds, "rounds", minimum=1)
    max_ign = unit(max_ignorance)
    max_conf = unit(max_conflict)
    min_conf = unit(min_confidence)
    trust = validate_trust(initial_trust, clean_panel.keys())

    round_traces: list[dict[str, Any]] = []
    joint = Mass((0.0,) * size)
    updates: dict[str, Update] = {}
    final_conflict = 0.0

    for round_idx in range(1, clean_rounds + 1):
        calibrated = [
            clean_panel[name].mass.discount(trust[name], clean_panel[name].quality)
            for name in sorted(clean_panel)
        ]
        joint, updates = debate(clean_panel, trust)
        final_conflict = dempster_conflict_mass(calibrated, size)
        probs = joint.probabilities()
        action, reason = _decide_from_probs(
            probs,
            clean_choices,
            min_confidence=min_conf,
            ignorance=joint.ignorance,
            max_ignorance=max_ign,
            conflict_mass=final_conflict,
            max_conflict=max_conf,
        )
        round_traces.append(
            {
                "round": round_idx,
                "probabilities": {
                    label: round(prob, 6) for label, prob in zip(clean_choices, probs, strict=True)
                },
                "ignorance": round(joint.ignorance, 6),
                "entropy_bits": round(joint.entropy(), 6),
                "conflict_mass": round(final_conflict, 6),
                "decision": action,
                "reason": reason,
                "updates": {
                    name: {
                        "previous_trust": round(row.previous, 6),
                        "quality": round(row.quality, 6),
                        "gain_bits": round(row.gain_bits, 6),
                        "next_trust": round(row.current, 6),
                    }
                    for name, row in sorted(updates.items())
                },
            }
        )
        trust = {name: updates[name].current for name in sorted(updates)}

    final_probs = joint.probabilities()
    final_decision, final_reason = _decide_from_probs(
        final_probs,
        clean_choices,
        min_confidence=min_conf,
        ignorance=joint.ignorance,
        max_ignorance=max_ign,
        conflict_mass=final_conflict,
        max_conflict=max_conf,
    )

    maj_probs = majority_vote_probs(clean_panel, size)
    qwa_probs = quality_weighted_probs(clean_panel, size)
    hqa_probs = highest_quality_probs(clean_panel, size)

    baselines = {
        "majority_vote": {
            "decision": _decide_from_probs(maj_probs, clean_choices, min_confidence=min_conf)[0],
            "probabilities": {
                label: round(prob, 6) for label, prob in zip(clean_choices, maj_probs, strict=True)
            },
        },
        "quality_weighted_average": {
            "decision": _decide_from_probs(qwa_probs, clean_choices, min_confidence=min_conf)[0],
            "probabilities": {
                label: round(prob, 6) for label, prob in zip(clean_choices, qwa_probs, strict=True)
            },
        },
        "highest_quality_argmax": {
            "decision": _decide_from_probs(hqa_probs, clean_choices, min_confidence=min_conf)[0],
            "probabilities": {
                label: round(prob, 6) for label, prob in zip(clean_choices, hqa_probs, strict=True)
            },
        },
    }

    return {
        "decision": final_decision,
        "reason": final_reason,
        "probabilities": {
            label: round(prob, 6) for label, prob in zip(clean_choices, final_probs, strict=True)
        },
        "ignorance": round(joint.ignorance, 6),
        "entropy_bits": round(joint.entropy(), 6),
        "conflict_mass": round(final_conflict, 6),
        "final_trust": {name: round(val, 6) for name, val in sorted(trust.items())},
        "rounds": round_traces,
        "baselines": baselines,
    }


def _one_hot_mass(size: int, idx: int, confidence: float, secondary: tuple[int, float] | None = None) -> Mass:
    vec = [0.0] * size
    vec[idx] = confidence
    if secondary is not None:
        vec[secondary[0]] = secondary[1]
    return safe_mass(vec)


def build_incident_suite(seed: int = 42, *, scale: int = 1) -> list[IncidentCase]:
    """Generate a deterministic multi-regime production incident triage suite.

    Covers four distinct operational regimes per scale block (16 incidents/block):
      - stale_majority_dissent (5): 4 correlated legacy alerts vs 1 high-quality direct probe.
      - hedged_specialist_corroboration (5): 1 high-quality generalist with partial ignorance
        leaning to the wrong cause vs 2-3 corroborating direct specialists.
      - ambiguous_escalation (4): weak-coverage alerts or direct high-quality contradictions
        where safe human escalation is required.
      - clear_consensus (2): agreeing direct diagnostics where immediate diagnosis is safe.
    """
    clean_seed = validate_int(seed, "seed")
    clean_scale = validate_int(scale, "scale", minimum=1)
    rng = random.Random(clean_seed)
    size = len(DEFAULT_CHOICES)
    cases: list[IncidentCase] = []

    for block in range(clean_scale):
        # Regime 1: 4 correlated stale alerts vs 1 direct high-quality dissenter (5 cases)
        for i in range(5):
            true_idx = (block + i) % size
            wrong_idx = (true_idx + 1) % size
            panel = {
                "alert_aggregator": Opinion(
                    _one_hot_mass(size, wrong_idx, round(rng.uniform(0.84, 0.90), 3)),
                    round(rng.uniform(0.60, 0.66), 3),
                ),
                "dashboard_cache": Opinion(
                    _one_hot_mass(size, wrong_idx, round(rng.uniform(0.84, 0.90), 3)),
                    round(rng.uniform(0.60, 0.66), 3),
                ),
                "log_heuristic": Opinion(
                    _one_hot_mass(size, wrong_idx, round(rng.uniform(0.82, 0.88), 3)),
                    round(rng.uniform(0.58, 0.65), 3),
                ),
                "synthetic_ping": Opinion(
                    _one_hot_mass(size, wrong_idx, round(rng.uniform(0.82, 0.88), 3)),
                    round(rng.uniform(0.58, 0.65), 3),
                ),
                "direct_ebpf_probe": Opinion(
                    _one_hot_mass(size, true_idx, round(rng.uniform(0.92, 0.96), 3)),
                    round(rng.uniform(0.92, 0.98), 3),
                ),
            }
            cases.append(
                IncidentCase(
                    incident_id=f"inc-b{block}-dissent-{i + 1}",
                    regime="stale_majority_dissent",
                    choices=DEFAULT_CHOICES,
                    panel=panel,
                    expected_action=DEFAULT_CHOICES[true_idx],
                )
            )

        # Regime 2: 1 highest-quality generalist leaning wrong vs 2 corroborating specialists (5 cases)
        for i in range(5):
            true_idx = (block + i + 2) % size
            wrong_idx = (true_idx + 1) % size
            panel = {
                "generalist_auditor": Opinion(
                    _one_hot_mass(
                        size,
                        wrong_idx,
                        round(rng.uniform(0.52, 0.58), 3),
                        secondary=(true_idx, round(rng.uniform(0.05, 0.10), 3)),
                    ),
                    round(rng.uniform(0.94, 0.98), 3),
                ),
                "db_lock_inspector": Opinion(
                    _one_hot_mass(size, true_idx, round(rng.uniform(0.84, 0.90), 3)),
                    round(rng.uniform(0.82, 0.87), 3),
                ),
                "kernel_trace_agent": Opinion(
                    _one_hot_mass(size, true_idx, round(rng.uniform(0.84, 0.90), 3)),
                    round(rng.uniform(0.82, 0.87), 3),
                ),
                "traffic_replay_probe": Opinion(
                    _one_hot_mass(size, true_idx, round(rng.uniform(0.74, 0.80), 3)),
                    round(rng.uniform(0.75, 0.80), 3),
                ),
            }
            cases.append(
                IncidentCase(
                    incident_id=f"inc-b{block}-corrob-{i + 1}",
                    regime="hedged_specialist_corroboration",
                    choices=DEFAULT_CHOICES,
                    panel=panel,
                    expected_action=DEFAULT_CHOICES[true_idx],
                )
            )

        # Regime 3: Ambiguous weak coverage (2) & direct high-quality contradiction (2)
        for i in range(2):
            suspect_idx = (block + i) % size
            panel = {
                "stale_wiki_check": Opinion(
                    _one_hot_mass(size, suspect_idx, round(rng.uniform(0.65, 0.72), 3)),
                    round(rng.uniform(0.28, 0.36), 3),
                ),
                "sampled_log_grep": Opinion(
                    _one_hot_mass(size, suspect_idx, round(rng.uniform(0.65, 0.72), 3)),
                    round(rng.uniform(0.28, 0.36), 3),
                ),
                "cached_metric_rule": Opinion(
                    _one_hot_mass(size, suspect_idx, round(rng.uniform(0.62, 0.70), 3)),
                    round(rng.uniform(0.25, 0.34), 3),
                ),
            }
            cases.append(
                IncidentCase(
                    incident_id=f"inc-b{block}-weakcov-{i + 1}",
                    regime="ambiguous_escalation",
                    choices=DEFAULT_CHOICES,
                    panel=panel,
                    expected_action=ESCALATE_ACTION,
                )
            )

        for i in range(2):
            idx_a = (block + i) % size
            idx_b = (idx_a + 1) % size
            panel = {
                "primary_probe_a": Opinion(
                    _one_hot_mass(size, idx_a, round(rng.uniform(0.93, 0.96), 3)),
                    round(rng.uniform(0.91, 0.94), 3),
                ),
                "primary_probe_b": Opinion(
                    _one_hot_mass(size, idx_b, round(rng.uniform(0.93, 0.96), 3)),
                    round(rng.uniform(0.89, 0.91), 3),
                ),
            }
            cases.append(
                IncidentCase(
                    incident_id=f"inc-b{block}-conflict-{i + 1}",
                    regime="ambiguous_escalation",
                    choices=DEFAULT_CHOICES,
                    panel=panel,
                    expected_action=ESCALATE_ACTION,
                )
            )

        # Regime 4: Clean consensus (2 cases)
        for i in range(2):
            true_idx = (block + i + 1) % size
            panel = {
                "direct_ebpf_probe": Opinion(
                    _one_hot_mass(size, true_idx, round(rng.uniform(0.86, 0.92), 3)),
                    round(rng.uniform(0.88, 0.95), 3),
                ),
                "db_lock_inspector": Opinion(
                    _one_hot_mass(size, true_idx, round(rng.uniform(0.82, 0.88), 3)),
                    round(rng.uniform(0.84, 0.90), 3),
                ),
                "log_heuristic": Opinion(
                    _one_hot_mass(size, true_idx, round(rng.uniform(0.75, 0.82), 3)),
                    round(rng.uniform(0.65, 0.72), 3),
                ),
            }
            cases.append(
                IncidentCase(
                    incident_id=f"inc-b{block}-consensus-{i + 1}",
                    regime="clear_consensus",
                    choices=DEFAULT_CHOICES,
                    panel=panel,
                    expected_action=DEFAULT_CHOICES[true_idx],
                )
            )

    return cases


def evaluate_incident_suite(
    cases: Sequence[IncidentCase],
    *,
    rounds: int = 3,
    max_ignorance: float = 0.45,
    max_conflict: float = 0.70,
    min_confidence: float = 0.55,
) -> dict[str, Any]:
    """Evaluate evidential debate and three baselines across an incident suite."""
    validate_non_empty_sequence(cases, "cases")
    seen_ids: set[str] = set()
    for case in cases:
        if not isinstance(case, IncidentCase):
            raise ValueError("each entry must be an IncidentCase")
        cid = validate_id(case.incident_id, "incident_id")
        if cid in seen_ids:
            raise ValueError(f"duplicate incident_id: {cid!r}")
        seen_ids.add(cid)
        case_choices = validate_choices(case.choices)
        if not isinstance(case.expected_action, str) or (
            case.expected_action != ESCALATE_ACTION and case.expected_action not in case_choices
        ):
            raise ValueError(f"expected_action {case.expected_action!r} not in choices")

    methods = ("evidential_debate", "majority_vote", "quality_weighted_average", "highest_quality_argmax")
    correct_counts = {m: 0 for m in methods}
    brier_sums = {m: 0.0 for m in methods}
    diagnosable_count = 0
    escalation_correct = {m: 0 for m in methods}
    escalation_total = 0
    case_reports: list[dict[str, Any]] = []

    for case in cases:
        outcome = triage_incident(
            case.panel,
            case.choices,
            rounds=rounds,
            max_ignorance=max_ignorance,
            max_conflict=max_conflict,
            min_confidence=min_confidence,
        )
        decisions = {
            "evidential_debate": outcome["decision"],
            "majority_vote": outcome["baselines"]["majority_vote"]["decision"],
            "quality_weighted_average": outcome["baselines"]["quality_weighted_average"]["decision"],
            "highest_quality_argmax": outcome["baselines"]["highest_quality_argmax"]["decision"],
        }
        probs_map = {
            "evidential_debate": [outcome["probabilities"][c] for c in case.choices],
            "majority_vote": [outcome["baselines"]["majority_vote"]["probabilities"][c] for c in case.choices],
            "quality_weighted_average": [
                outcome["baselines"]["quality_weighted_average"]["probabilities"][c] for c in case.choices
            ],
            "highest_quality_argmax": [
                outcome["baselines"]["highest_quality_argmax"]["probabilities"][c] for c in case.choices
            ],
        }

        is_escalation = case.expected_action == ESCALATE_ACTION
        if is_escalation:
            escalation_total += 1
        else:
            diagnosable_count += 1
            target_idx = case.choices.index(case.expected_action)
            for method in methods:
                brier_sums[method] = fsum((brier_sums[method], brier_score(probs_map[method], target_idx)))

        for method in methods:
            if decisions[method] == case.expected_action:
                correct_counts[method] += 1
                if is_escalation:
                    escalation_correct[method] += 1

        case_reports.append(
            {
                "incident_id": case.incident_id,
                "regime": case.regime,
                "expected_action": case.expected_action,
                "evidential_decision": outcome["decision"],
                "reason": outcome["reason"],
                "ignorance": outcome["ignorance"],
                "conflict_mass": outcome["conflict_mass"],
                "baseline_decisions": {
                    k: decisions[k]
                    for k in ("majority_vote", "quality_weighted_average", "highest_quality_argmax")
                },
            }
        )

    total = len(cases)
    accuracies = {m: round(correct_counts[m] / total, 4) for m in methods}
    mean_brier = {
        m: round(brier_sums[m] / diagnosable_count, 4) if diagnosable_count else 0.0
        for m in methods
    }
    escalation_recall = {
        m: round(escalation_correct[m] / escalation_total, 4) if escalation_total else 1.0
        for m in methods
    }

    best_baseline_acc = max(
        accuracies["majority_vote"],
        accuracies["quality_weighted_average"],
        accuracies["highest_quality_argmax"],
    )
    metrics = {
        "incidents_evaluated": total,
        "evidential_accuracy": accuracies["evidential_debate"],
        "majority_vote_accuracy": accuracies["majority_vote"],
        "quality_weighted_accuracy": accuracies["quality_weighted_average"],
        "highest_quality_accuracy": accuracies["highest_quality_argmax"],
        "accuracy_gain_over_best_baseline": round(accuracies["evidential_debate"] - best_baseline_acc, 4),
        "evidential_brier": mean_brier["evidential_debate"],
        "quality_weighted_brier": mean_brier["quality_weighted_average"],
        "highest_quality_brier": mean_brier["highest_quality_argmax"],
        "evidential_escalation_recall": escalation_recall["evidential_debate"],
        "best_baseline_escalation_recall": max(
            escalation_recall["majority_vote"],
            escalation_recall["quality_weighted_average"],
            escalation_recall["highest_quality_argmax"],
        ),
    }
    return {
        "metrics": metrics,
        "accuracies": accuracies,
        "mean_brier": mean_brier,
        "escalation_recall": escalation_recall,
        "cases": case_reports,
    }


def run_use_case(seed: int = 42, *, rounds: int = 3) -> dict[str, Any]:
    """Execute the default offline incident root-cause triage scenario."""
    cases = build_incident_suite(seed=seed, scale=1)
    evaluation = evaluate_incident_suite(cases, rounds=rounds)
    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": evaluation["metrics"],
        "result": {
            "seed": seed,
            "rounds": rounds,
            "accuracies": evaluation["accuracies"],
            "mean_brier": evaluation["mean_brier"],
            "escalation_recall": evaluation["escalation_recall"],
            "sample_cases": evaluation["cases"][:6],
        },
    }
