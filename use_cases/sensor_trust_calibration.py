"""Use Case 2: Cross-episode persistent trust calibration for streaming sensors.

Maintains per-sensor trust across a stream of sequential monitoring episodes
using leave-one-out entropy updates. Early episodes separate calibrated direct
instruments from drifted legacy sensors; later episodes evaluate accuracy when
external evidence-quality scoring becomes noisy or equalized across sensors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import fsum
import random
from typing import Any

from fusion.masses import Mass, unit
from fusion.trust import Opinion, debate

from ._baselines import (
    brier_score,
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

SLUG = "sensor_trust_calibration"
TITLE = "Cross-Episode Persistent Sensor Trust Calibration"
SUMMARY = (
    "Carries earned leave-one-out trust across streaming diagnostic episodes so "
    "calibrated instruments override drifted majority sensors even under noisy quality scores."
)

DEFAULT_STATES: tuple[str, ...] = (
    "nominal",
    "bearing_wear",
    "thermal_runaway",
)
CALIBRATED_SENSORS: tuple[str, ...] = ("laser_vibrometer", "ir_array_probe")
DRIFTED_SENSORS: tuple[str, ...] = ("rpm_heuristic", "case_thermistor", "acoustic_legacy")


@dataclass(frozen=True)
class MonitoringEpisode:
    """Single timestamped monitoring episode from a fixed sensor fleet."""

    episode_id: str
    phase: str
    true_state: str
    panel: dict[str, Opinion]


def _one_hot_mass(size: int, idx: int, confidence: float) -> Mass:
    vec = [0.0] * size
    vec[idx] = confidence
    return safe_mass(vec)


def _predict_state(probs: Sequence[float], states: Sequence[str]) -> str:
    winner = unique_argmax_index(probs)
    return states[winner] if winner is not None else "undecided"


def build_sensor_stream(
    seed: int = 42,
    *,
    calibration_episodes: int = 5,
    deployment_episodes: int = 7,
) -> list[MonitoringEpisode]:
    """Generate a deterministic stream of calibration and degraded-referee episodes."""
    clean_seed = validate_int(seed, "seed")
    n_cal = validate_int(calibration_episodes, "calibration_episodes", minimum=1)
    n_dep = validate_int(deployment_episodes, "deployment_episodes", minimum=1)
    rng = random.Random(clean_seed)
    size = len(DEFAULT_STATES)
    episodes: list[MonitoringEpisode] = []

    # Phase 1: Calibration episodes where high-quality direct sensors corroborate each
    # other against the drifted majority, building trust via positive entropy gain across rounds.
    for idx in range(n_cal):
        true_idx = 1 if idx % 2 == 0 else 2
        wrong_idx = 0
        panel: dict[str, Opinion] = {}
        for name in DRIFTED_SENSORS:
            panel[name] = Opinion(
                _one_hot_mass(size, wrong_idx, round(rng.uniform(0.84, 0.90), 3)),
                round(rng.uniform(0.56, 0.64), 3),
            )
        # Vary confidence margins across the two corroborating calibrated instruments.
        for s_idx, name in enumerate(CALIBRATED_SENSORS):
            conf = round(rng.uniform(0.90, 0.95), 3) if (idx + s_idx) % 2 == 0 else round(rng.uniform(0.82, 0.88), 3)
            panel[name] = Opinion(
                _one_hot_mass(size, true_idx, conf),
                round(rng.uniform(0.88, 0.96), 3),
            )
        episodes.append(
            MonitoringEpisode(
                episode_id=f"ep-cal-{idx + 1:02d}",
                phase="calibration",
                true_state=DEFAULT_STATES[true_idx],
                panel=panel,
            )
        )

    # Phase 2: Deployment episodes where referee quality scores are noisy/equalized.
    # Include both drifted-fault episodes (where stateless baselines fail) and nominal consensus episodes.
    for idx in range(n_dep):
        is_nominal_consensus = (idx >= n_dep - 2) if n_dep >= 4 else (idx == n_dep - 1)
        if is_nominal_consensus:
            true_idx = 0
            panel = {}
            for name in DRIFTED_SENSORS:
                panel[name] = Opinion(
                    _one_hot_mass(size, 0, round(rng.uniform(0.80, 0.86), 3)),
                    round(rng.uniform(0.72, 0.77), 3),
                )
            for name in CALIBRATED_SENSORS:
                panel[name] = Opinion(
                    _one_hot_mass(size, 0, round(rng.uniform(0.86, 0.92), 3)),
                    round(rng.uniform(0.74, 0.78), 3),
                )
        else:
            true_idx = 1 if idx % 2 == 0 else 2
            wrong_idx = 0
            panel = {}
            # Noisy referee assigns slightly higher quality to a drifted sensor than calibrated ones.
            drifted_qualities = [
                round(rng.uniform(0.77, 0.79), 3),
                round(rng.uniform(0.73, 0.76), 3),
                round(rng.uniform(0.72, 0.75), 3),
            ]
            for name, qual in zip(DRIFTED_SENSORS, drifted_qualities, strict=True):
                panel[name] = Opinion(
                    _one_hot_mass(size, wrong_idx, round(rng.uniform(0.82, 0.88), 3)),
                    qual,
                )
            for name in CALIBRATED_SENSORS:
                panel[name] = Opinion(
                    _one_hot_mass(size, true_idx, round(rng.uniform(0.88, 0.94), 3)),
                    round(rng.uniform(0.70, 0.74), 3),
                )
        episodes.append(
            MonitoringEpisode(
                episode_id=f"ep-dep-{idx + 1:02d}",
                phase="degraded_referee",
                true_state=DEFAULT_STATES[true_idx],
                panel=panel,
            )
        )

    return episodes


def run_trust_calibration_stream(
    episodes: Sequence[MonitoringEpisode],
    states: Sequence[str] = DEFAULT_STATES,
    *,
    rounds_per_episode: int = 2,
    initial_trust: Mapping[str, float] | None = None,
    trust_floor: float = 0.05,
) -> dict[str, Any]:
    """Process sequential monitoring episodes while carrying trust forward across episodes."""
    clean_states = validate_choices(states)
    size = len(clean_states)
    validate_non_empty_sequence(episodes, "episodes")
    clean_rounds = validate_int(rounds_per_episode, "rounds_per_episode", minimum=1)
    clean_floor = unit(trust_floor)

    seen_ids: set[str] = set()
    if not isinstance(episodes[0], MonitoringEpisode):
        raise ValueError("each entry must be a MonitoringEpisode")
    first_panel = validate_panel(episodes[0].panel, size)
    expected_agents = sorted(first_panel.keys())
    trust = validate_trust(initial_trust, expected_agents)
    starting_trust = dict(trust)

    methods = (
        "persistent_evidential",
        "stateless_evidential",
        "majority_vote",
        "quality_weighted_average",
        "highest_quality_argmax",
    )
    correct_all = {m: 0 for m in methods}
    correct_dep = {m: 0 for m in methods}
    brier_all = {m: 0.0 for m in methods}
    brier_dep = {m: 0.0 for m in methods}
    dep_total = 0

    trace: list[dict[str, Any]] = []

    for episode in episodes:
        if not isinstance(episode, MonitoringEpisode):
            raise ValueError("each entry must be a MonitoringEpisode")
        eid = validate_id(episode.episode_id, "episode_id")
        if eid in seen_ids:
            raise ValueError(f"duplicate episode_id: {eid!r}")
        seen_ids.add(eid)
        if not isinstance(episode.true_state, str) or episode.true_state not in clean_states:
            raise ValueError(f"true_state {episode.true_state!r} not in states")

        clean_panel = validate_panel(episode.panel, size)
        if sorted(clean_panel.keys()) != expected_agents:
            raise ValueError("all episodes in a stream must share the exact same sensor fleet")

        # Persistent evidential debate: carry trust across episodes with bounded floor
        # so recovered sensors are never permanently silenced.
        episode_trust_in = dict(trust)
        joint = Mass((0.0,) * size)
        for _ in range(clean_rounds):
            joint, updates = debate(clean_panel, trust)
            trust = {
                name: max(clean_floor, updates[name].current)
                for name in expected_agents
            }
        pers_probs = joint.probabilities()

        # Stateless evidential baseline: resets trust to 0.5 on every episode.
        stateless_trust = dict.fromkeys(expected_agents, 0.5)
        stateless_joint = Mass((0.0,) * size)
        for _ in range(clean_rounds):
            stateless_joint, stateless_updates = debate(clean_panel, stateless_trust)
            stateless_trust = {name: stateless_updates[name].current for name in expected_agents}
        stateless_probs = stateless_joint.probabilities()

        maj_probs = majority_vote_probs(clean_panel, size)
        qwa_probs = quality_weighted_probs(clean_panel, size)
        hqa_probs = highest_quality_probs(clean_panel, size)

        probs_by_method = {
            "persistent_evidential": pers_probs,
            "stateless_evidential": stateless_probs,
            "majority_vote": maj_probs,
            "quality_weighted_average": qwa_probs,
            "highest_quality_argmax": hqa_probs,
        }
        preds_by_method = {
            m: _predict_state(p, clean_states) for m, p in probs_by_method.items()
        }

        target_idx = clean_states.index(episode.true_state)
        is_dep = episode.phase == "degraded_referee"
        if is_dep:
            dep_total += 1
        for method in methods:
            score_b = brier_score(probs_by_method[method], target_idx)
            brier_all[method] = fsum((brier_all[method], score_b))
            hit = preds_by_method[method] == episode.true_state
            if hit:
                correct_all[method] += 1
                if is_dep:
                    correct_dep[method] += 1
            if is_dep:
                brier_dep[method] = fsum((brier_dep[method], score_b))

        trace.append(
            {
                "episode_id": episode.episode_id,
                "phase": episode.phase,
                "true_state": episode.true_state,
                "prediction": preds_by_method["persistent_evidential"],
                "ignorance": round(joint.ignorance, 6),
                "entropy_bits": round(joint.entropy(), 6),
                "trust_before": {k: round(v, 6) for k, v in sorted(episode_trust_in.items())},
                "trust_after": {k: round(v, 6) for k, v in sorted(trust.items())},
                "baseline_predictions": {
                    m: preds_by_method[m] for m in methods if m != "persistent_evidential"
                },
            }
        )

    total = len(episodes)
    overall_accuracy = {m: round(correct_all[m] / total, 4) for m in methods}
    deployment_accuracy = {
        m: round(correct_dep[m] / dep_total, 4) if dep_total else overall_accuracy[m]
        for m in methods
    }
    deployment_brier = {
        m: round(brier_dep[m] / dep_total, 4) if dep_total else round(brier_all[m] / total, 4)
        for m in methods
    }

    cal_present = [name for name in CALIBRATED_SENSORS if name in trust]
    drift_present = [name for name in DRIFTED_SENSORS if name in trust]
    mean_cal_trust = round(fsum(trust[n] for n in cal_present) / len(cal_present), 4) if cal_present else 0.0
    mean_drift_trust = round(fsum(trust[n] for n in drift_present) / len(drift_present), 4) if drift_present else 0.0
    trust_gap = round(mean_cal_trust - mean_drift_trust, 4)
    trust_spread = round(max(trust.values()) - min(trust.values()), 4)

    best_stateless_dep_acc = max(
        deployment_accuracy["stateless_evidential"],
        deployment_accuracy["majority_vote"],
        deployment_accuracy["quality_weighted_average"],
        deployment_accuracy["highest_quality_argmax"],
    )

    metrics = {
        "episodes_evaluated": total,
        "degraded_referee_episodes": dep_total,
        "persistent_overall_accuracy": overall_accuracy["persistent_evidential"],
        "persistent_deployment_accuracy": deployment_accuracy["persistent_evidential"],
        "stateless_evidential_deployment_accuracy": deployment_accuracy["stateless_evidential"],
        "majority_vote_deployment_accuracy": deployment_accuracy["majority_vote"],
        "quality_weighted_deployment_accuracy": deployment_accuracy["quality_weighted_average"],
        "highest_quality_deployment_accuracy": deployment_accuracy["highest_quality_argmax"],
        "deployment_accuracy_gain_over_best_stateless": round(
            deployment_accuracy["persistent_evidential"] - best_stateless_dep_acc, 4
        ),
        "persistent_deployment_brier": deployment_brier["persistent_evidential"],
        "quality_weighted_deployment_brier": deployment_brier["quality_weighted_average"],
        "mean_calibrated_trust": mean_cal_trust,
        "mean_drifted_trust": mean_drift_trust,
        "trust_separation_gap": trust_gap,
        "trust_spread": trust_spread,
    }

    return {
        "metrics": metrics,
        "initial_trust": {k: round(v, 6) for k, v in sorted(starting_trust.items())},
        "final_trust": {k: round(v, 6) for k, v in sorted(trust.items())},
        "overall_accuracy": overall_accuracy,
        "deployment_accuracy": deployment_accuracy,
        "deployment_brier": deployment_brier,
        "episodes": trace,
    }


def run_use_case(seed: int = 42, *, rounds_per_episode: int = 2) -> dict[str, Any]:
    """Execute the default offline persistent sensor trust calibration scenario."""
    episodes = build_sensor_stream(seed=seed)
    outcome = run_trust_calibration_stream(episodes, rounds_per_episode=rounds_per_episode)
    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": outcome["metrics"],
        "result": {
            "seed": seed,
            "rounds_per_episode": rounds_per_episode,
            "final_trust": outcome["final_trust"],
            "overall_accuracy": outcome["overall_accuracy"],
            "deployment_accuracy": outcome["deployment_accuracy"],
            "deployment_brier": outcome["deployment_brier"],
            "episode_trace_tail": outcome["episodes"][-4:],
        },
    }
