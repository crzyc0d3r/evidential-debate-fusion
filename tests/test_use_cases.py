"""Comprehensive unit, invariant, isolation, CLI, and benchmark tests for use_cases."""

from __future__ import annotations

from copy import deepcopy
from itertools import permutations
import json
from math import fsum, isfinite
import os
from pathlib import Path
import subprocess
import sys
import tracemalloc
import typing
import unittest

from benchmarks import run_benchmarks
from fusion.masses import Mass
from fusion.trust import Opinion
from use_cases import (
    get_use_case_runner,
    incident_root_cause_triage as uc1,
    list_use_case_slugs,
    release_gate_escalation as uc3,
    run_all_use_cases,
    sensor_trust_calibration as uc2,
)
from use_cases._baselines import (
    brier_score,
    dempster_conflict_mass,
    highest_quality_probs,
    majority_vote_probs,
    normalize_probabilities,
    quality_weighted_probs,
    safe_mass,
    validate_id,
    validate_int,
    validate_non_empty_sequence,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _offline_env(**extra: str) -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "PYTHONWARNINGS",
    ):
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(extra)
    return env


class BaselineAndConflictMathTests(unittest.TestCase):
    def test_dempster_conflict_exact_and_order_invariant(self):
        # Vacuous / agreeing masses have zero conflict (including 5 identical agreeing sources).
        self.assertEqual(dempster_conflict_mass([Mass((0.0, 0.0)), Mass((0.6, 0.0))], 2), 0.0)
        self.assertEqual(dempster_conflict_mass([Mass((0.86, 0.0, 0.0))] * 5, 3), 0.0)
        # Non-Mass element raises ValueError.
        with self.assertRaises(ValueError):
            dempster_conflict_mass(["not_a_mass"], 2)  # type: ignore[list-item]
        # Exact pairwise conflict: 0.5 * 0.5 = 0.25.
        self.assertAlmostEqual(
            dempster_conflict_mass([Mass((0.5, 0.0)), Mass((0.0, 0.5))], 2),
            0.25,
            places=12,
        )
        # Total conflict -> 1.0.
        self.assertEqual(
            dempster_conflict_mass([Mass((1.0, 0.0)), Mass((0.0, 1.0))], 2),
            1.0,
        )
        # Three-source conflict is order-invariant for non-degenerate masses.
        masses = [Mass((0.5, 0.1, 0.0)), Mass((0.1, 0.6, 0.0)), Mass((0.0, 0.2, 0.4))]
        expected = dempster_conflict_mass(masses, 3)
        self.assertGreater(expected, 0.0)
        self.assertLess(expected, 1.0)
        for perm in permutations(masses):
            self.assertAlmostEqual(dempster_conflict_mass(perm, 3), expected, places=12)

    def test_probability_normalization_no_fp_overshoot(self):
        cases = [
            [0.0, 0.0, 0.0],
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            [0.1, 0.2, 0.7],
            [1e-16, 1.0, 1e-16],
            [0.33333333333333337, 0.33333333333333337, 0.33333333333333337],
            [7.0, 11.0, 13.0, 17.0],
            [1e308, 1e308],
        ]
        for weights in cases:
            probs = normalize_probabilities(weights)
            self.assertEqual(len(probs), len(weights))
            for p in probs:
                self.assertTrue(isfinite(p))
                self.assertGreaterEqual(p, 0.0)
                self.assertLessEqual(p, 1.0)
            self.assertLessEqual(fsum(probs), 1.0)
            self.assertAlmostEqual(fsum(probs), 1.0, places=12)

    def test_quality_weighted_and_baselines_exact_values_and_edge_cases(self):
        # Asymmetric qualities MUST drive quality_weighted_probs (kills unweighted average mutant).
        # high_q pignistic = (0.95, 0.05) with weight 0.95; low_q pignistic = (0.05, 0.95) with weight 0.05.
        # Weighted = (0.95*0.95 + 0.05*0.05, 0.95*0.05 + 0.05*0.95) = (0.905, 0.095).
        asym = {
            "high_q": Opinion(Mass((0.9, 0.0)), 0.95),
            "low_q": Opinion(Mass((0.0, 0.9)), 0.05),
        }
        qwa = quality_weighted_probs(asym, 2)
        self.assertAlmostEqual(qwa[0], 0.905, places=12)
        self.assertAlmostEqual(qwa[1], 0.095, places=12)
        # Majority vote ignores quality -> exact (0.5, 0.5).
        self.assertEqual(majority_vote_probs(asym, 2), (0.5, 0.5))
        # Highest quality selects only high_q -> exact (0.95, 0.05).
        hqa = highest_quality_probs(asym, 2)
        self.assertAlmostEqual(hqa[0], 0.95, places=12)
        self.assertAlmostEqual(hqa[1], 0.05, places=12)

        # Tied highest-quality agents MUST be averaged (kills returning only the first tied agent).
        tied_top = {
            "a": Opinion(Mass((0.8, 0.0)), 0.9),
            "b": Opinion(Mass((0.0, 0.8)), 0.9),
            "low": Opinion(Mass((0.9, 0.0)), 0.4),
        }
        hqa_tied = highest_quality_probs(tied_top, 2)
        self.assertAlmostEqual(hqa_tied[0], 0.5, places=12)
        self.assertAlmostEqual(hqa_tied[1], 0.5, places=12)
        # Majority vote counts 2 for index 0 vs 1 for index 1 -> exact (2/3, 1/3).
        maj_tied = majority_vote_probs(tied_top, 2)
        self.assertAlmostEqual(maj_tied[0], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(maj_tied[1], 1.0 / 3.0, places=12)

        # Edge cases with 3 choices, zero quality, and vacuous agent.
        panel = {
            "a": Opinion(Mass((0.3333333333333333, 0.3333333333333333, 0.3333333333333333)), 0.7),
            "b": Opinion(Mass((0.1, 0.2, 0.7)), 0.7),
            "c": Opinion(Mass((0.0, 0.0, 0.0)), 0.0),
        }
        for fn in (majority_vote_probs, quality_weighted_probs, highest_quality_probs):
            probs = fn(panel, 3)
            self.assertEqual(len(probs), 3)
            self.assertLessEqual(fsum(probs), 1.0)
            self.assertAlmostEqual(fsum(probs), 1.0, places=12)
            for p in probs:
                self.assertGreaterEqual(p, 0.0)
                self.assertLessEqual(p, 1.0)

        # All-zero quality falls back to uniform cleanly.
        zero_q = {"a": Opinion(Mass((0.8, 0.0)), 0.0), "b": Opinion(Mass((0.0, 0.8)), 0.0)}
        self.assertEqual(quality_weighted_probs(zero_q, 2), (0.5, 0.5))

    def test_safe_mass_and_validators(self):
        # Sub-ULP overshoot is safely clamped without raising.
        m = safe_mass([0.5, 0.5 + 1e-16])
        self.assertLessEqual(fsum(m.singletons), 1.0)
        # Genuine sum overshoot still raises ValueError.
        with self.assertRaises(ValueError):
            safe_mass([0.6, 0.5])
        with self.assertRaises(ValueError):
            validate_int(True, "seed")
        with self.assertRaises(ValueError):
            validate_int(0, "rounds", minimum=1)
        self.assertAlmostEqual(brier_score((1.0, 0.0), 0), 0.0)
        self.assertAlmostEqual(brier_score((0.0, 1.0), 0), 2.0)
        self.assertAlmostEqual(brier_score((0.25, 0.25, 0.25, 0.25), 2), 0.75)
        with self.assertRaises(ValueError):
            brier_score((0.5, 0.5), True)
        # Runtime type-hint resolution must succeed on shared validators and public runners.
        for fn in (
            validate_id,
            validate_non_empty_sequence,
            uc1.triage_incident,
            uc2.run_trust_calibration_stream,
            uc3.evaluate_release_candidate,
            run_benchmarks,
        ):
            hints = typing.get_type_hints(fn)
            self.assertIn("return", hints)


class IncidentRootCauseTriageTests(unittest.TestCase):
    def test_multi_round_dissent_flips_majority(self):
        panel = {
            "alert_1": Opinion(Mass((0.0, 0.88, 0.0, 0.0)), 0.62),
            "alert_2": Opinion(Mass((0.0, 0.88, 0.0, 0.0)), 0.62),
            "alert_3": Opinion(Mass((0.0, 0.86, 0.0, 0.0)), 0.60),
            "alert_4": Opinion(Mass((0.0, 0.86, 0.0, 0.0)), 0.60),
            "ebpf_probe": Opinion(Mass((0.94, 0.0, 0.0, 0.0)), 0.95),
        }
        out = uc1.triage_incident(panel, rounds=3)
        self.assertEqual(len(out["rounds"]), 3)
        # Round 1 still favors the stale majority; high-quality dissenter gets +0.40 trust jump.
        r1 = out["rounds"][0]
        self.assertEqual(r1["decision"], "bad_deploy")
        self.assertLess(r1["updates"]["ebpf_probe"]["gain_bits"], 0.0)
        self.assertAlmostEqual(r1["updates"]["ebpf_probe"]["next_trust"], 0.9, places=6)
        # Round 3 overturns the stale majority with high confidence.
        self.assertEqual(out["decision"], "database_lock")
        self.assertEqual(out["reason"], "confident_diagnosis")
        self.assertGreater(out["probabilities"]["database_lock"], 0.70)
        self.assertEqual(out["baselines"]["majority_vote"]["decision"], "bad_deploy")
        self.assertEqual(out["baselines"]["quality_weighted_average"]["decision"], "bad_deploy")

    def test_isolated_escalation_triggers(self):
        # 1. high_ignorance trigger isolated (zero conflict, low quality -> huge ignorance).
        weak_panel = {
            "s1": Opinion(Mass((0.70, 0.0, 0.0, 0.0)), 0.30),
            "s2": Opinion(Mass((0.70, 0.0, 0.0, 0.0)), 0.30),
        }
        res_ign = uc1.triage_incident(weak_panel, rounds=2, max_ignorance=0.45, max_conflict=0.95)
        self.assertEqual(res_ign["decision"], uc1.ESCALATE_ACTION)
        self.assertEqual(res_ign["reason"], "high_ignorance")
        self.assertGreater(res_ign["ignorance"], 0.45)
        res_ign_relaxed = uc1.triage_incident(weak_panel, rounds=2, max_ignorance=0.95, min_confidence=0.30)
        self.assertEqual(res_ign_relaxed["decision"], "database_lock")

        # 2. high_conflict trigger isolated (low ignorance, strong contradiction).
        conflict_panel = {
            "p1": Opinion(Mass((0.95, 0.0, 0.0, 0.0)), 0.93),
            "p2": Opinion(Mass((0.0, 0.95, 0.0, 0.0)), 0.90),
        }
        res_conf = uc1.triage_incident(
            conflict_panel, rounds=3, max_ignorance=0.45, max_conflict=0.70, min_confidence=0.40
        )
        self.assertEqual(res_conf["decision"], uc1.ESCALATE_ACTION)
        self.assertEqual(res_conf["reason"], "high_conflict")
        self.assertGreater(res_conf["conflict_mass"], 0.70)
        res_conf_relaxed = uc1.triage_incident(
            conflict_panel, rounds=3, max_ignorance=0.45, max_conflict=0.99, min_confidence=0.40
        )
        self.assertEqual(res_conf_relaxed["decision"], "database_lock")

        # 3. tie trigger isolated.
        tie_panel = {
            "p1": Opinion(Mass((0.60, 0.0, 0.0, 0.0)), 0.90),
            "p2": Opinion(Mass((0.0, 0.60, 0.0, 0.0)), 0.90),
        }
        res_tie = uc1.triage_incident(tie_panel, rounds=2, max_ignorance=0.90, max_conflict=0.90, min_confidence=0.20)
        self.assertEqual(res_tie["decision"], uc1.ESCALATE_ACTION)
        self.assertEqual(res_tie["reason"], "tie")

        # 4. low_confidence trigger isolated.
        diffuse_panel = {
            "p1": Opinion(Mass((0.40, 0.30, 0.15, 0.0)), 0.95),
            "p2": Opinion(Mass((0.40, 0.30, 0.15, 0.0)), 0.95),
        }
        res_low = uc1.triage_incident(
            diffuse_panel, rounds=2, max_ignorance=0.90, max_conflict=0.95, min_confidence=0.75
        )
        self.assertEqual(res_low["decision"], uc1.ESCALATE_ACTION)
        self.assertEqual(res_low["reason"], "low_confidence")
        res_low_relaxed = uc1.triage_incident(
            diffuse_panel, rounds=2, max_ignorance=0.90, max_conflict=0.95, min_confidence=0.40
        )
        self.assertEqual(res_low_relaxed["decision"], "database_lock")

    def test_suite_outperforms_all_baselines(self):
        cases = uc1.build_incident_suite(seed=42, scale=1)
        result = uc1.evaluate_incident_suite(cases, rounds=3)
        m = result["metrics"]
        self.assertEqual(m["incidents_evaluated"], 16)
        self.assertEqual(m["evidential_accuracy"], 1.0)
        self.assertGreater(m["evidential_accuracy"], m["majority_vote_accuracy"])
        self.assertGreater(m["evidential_accuracy"], m["quality_weighted_accuracy"])
        self.assertGreater(m["evidential_accuracy"], m["highest_quality_accuracy"])
        self.assertGreaterEqual(m["accuracy_gain_over_best_baseline"], 0.35)
        self.assertLess(m["evidential_brier"], m["quality_weighted_brier"])
        self.assertLess(m["evidential_brier"], m["highest_quality_brier"])
        self.assertAlmostEqual(m["quality_weighted_brier"], 0.4521, places=3)
        self.assertEqual(m["evidential_escalation_recall"], 1.0)
        self.assertGreater(m["evidential_escalation_recall"], m["best_baseline_escalation_recall"])

    def test_copy_isolation_order_invariance_and_invalid_inputs(self):
        panel = {
            "z_agent": Opinion(Mass((0.90, 0.0, 0.0, 0.0)), 0.92),
            "a_agent": Opinion(Mass((0.0, 0.85, 0.0, 0.0)), 0.62),
        }
        init_trust = {"z_agent": 0.6, "a_agent": 0.4}
        init_trust_before = dict(init_trust)
        out1 = uc1.triage_incident(panel, rounds=2, initial_trust=init_trust)
        self.assertEqual(init_trust, init_trust_before)

        # Mutate deeply nested return structures; next call must be unaffected.
        out1_copy = deepcopy(out1)
        out1["probabilities"]["database_lock"] = -999.0
        out1["rounds"][0]["updates"]["a_agent"]["next_trust"] = -1.0
        out1["baselines"]["majority_vote"]["decision"] = "corrupted"
        out2 = uc1.triage_incident(dict(reversed(panel.items())), rounds=2, initial_trust=init_trust)
        self.assertEqual(out2, out1_copy)

        # Negative / invalid inputs (including mixed key types, whitespace/unhashable IDs, choices=None).
        with self.assertRaises(ValueError):
            uc1.triage_incident({})
        with self.assertRaises(ValueError):
            uc1.triage_incident({"a": Opinion(Mass((0.5, 0.0, 0.0, 0.0)), 0.9), 1: Opinion(Mass((0.5, 0.0, 0.0, 0.0)), 0.9)})
        with self.assertRaises(ValueError):
            uc1.triage_incident(panel, choices=("only_one",))
        with self.assertRaises(ValueError):
            uc1.triage_incident(panel, choices=("dup", "dup"))
        with self.assertRaises(ValueError):
            uc1.triage_incident(panel, rounds=0)
        with self.assertRaises(ValueError):
            uc1.triage_incident(panel, rounds=True)
        with self.assertRaises(ValueError):
            uc1.triage_incident(panel, max_ignorance=1.5)
        with self.assertRaises(ValueError):
            uc1.triage_incident(panel, max_conflict=-0.1)
        with self.assertRaises(ValueError):
            uc1.triage_incident(panel, min_confidence=float("nan"))
        with self.assertRaises(ValueError):
            uc1.triage_incident(panel, initial_trust={"wrong_key": 0.5})
        with self.assertRaises(ValueError):
            uc1.triage_incident(panel, initial_trust={1: 0.5, "a_agent": 0.5})
        with self.assertRaises(ValueError):
            uc1.evaluate_incident_suite([])
        with self.assertRaises(ValueError):
            uc1.evaluate_incident_suite((c for c in uc1.build_incident_suite(42)))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            uc1.evaluate_incident_suite({"a": 1})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            uc1.evaluate_incident_suite(123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            uc1.evaluate_incident_suite([uc1.IncidentCase("   ", "r", uc1.DEFAULT_CHOICES, panel, "database_lock")])
        with self.assertRaises(ValueError):
            uc1.evaluate_incident_suite([uc1.IncidentCase(["bad"], "r", uc1.DEFAULT_CHOICES, panel, "database_lock")])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            uc1.evaluate_incident_suite([uc1.IncidentCase("id-1", "r", None, panel, "database_lock")])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            uc1.build_incident_suite(seed=42, scale=0)


class SensorTrustCalibrationTests(unittest.TestCase):
    def test_persistent_trust_beats_stateless_and_all_baselines(self):
        episodes = uc2.build_sensor_stream(seed=42)
        outcome = uc2.run_trust_calibration_stream(episodes, rounds_per_episode=2)
        m = outcome["metrics"]
        self.assertEqual(m["episodes_evaluated"], 12)
        self.assertEqual(m["degraded_referee_episodes"], 7)
        self.assertEqual(m["persistent_overall_accuracy"], 1.0)
        self.assertEqual(m["persistent_deployment_accuracy"], 1.0)
        self.assertGreaterEqual(m["deployment_accuracy_gain_over_best_stateless"], 0.50)
        self.assertLess(m["stateless_evidential_deployment_accuracy"], 0.40)
        self.assertLess(m["majority_vote_deployment_accuracy"], 0.40)
        self.assertLess(m["quality_weighted_deployment_accuracy"], 0.40)
        self.assertLess(m["highest_quality_deployment_accuracy"], 0.40)
        self.assertLess(m["persistent_deployment_brier"], 0.05)
        self.assertLess(m["persistent_deployment_brier"], m["quality_weighted_deployment_brier"])
        self.assertGreaterEqual(m["mean_calibrated_trust"], 0.95)
        self.assertLessEqual(m["mean_drifted_trust"], 0.35)
        self.assertGreaterEqual(m["trust_separation_gap"], 0.60)

        # Verify trust carries forward strictly across consecutive episodes.
        ep0_after = outcome["episodes"][0]["trust_after"]
        ep1_before = outcome["episodes"][1]["trust_before"]
        self.assertEqual(ep0_after, ep1_before)
        self.assertAlmostEqual(ep0_after["laser_vibrometer"], 0.60, places=6)
        self.assertAlmostEqual(ep0_after["rpm_heuristic"], 0.40, places=6)
        self.assertAlmostEqual(outcome["episodes"][4]["trust_after"]["rpm_heuristic"], 0.05, places=6)

    def test_trust_floor_enforcement_and_custom_fleet(self):
        noisy_episodes = [
            uc2.MonitoringEpisode(
                episode_id=f"noise-{i}",
                phase="custom_phase",
                true_state="nominal",
                panel={
                    "good_sensor": Opinion(Mass((0.92, 0.0, 0.0)), 0.95),
                    "noisy_sensor": Opinion(Mass((0.0, 0.90, 0.0)), 0.30),
                },
            )
            for i in range(15)
        ]
        floored = uc2.run_trust_calibration_stream(noisy_episodes, rounds_per_episode=1, trust_floor=0.20)
        unfloored = uc2.run_trust_calibration_stream(noisy_episodes, rounds_per_episode=1, trust_floor=0.0)
        self.assertAlmostEqual(floored["final_trust"]["noisy_sensor"], 0.20, places=6)
        self.assertAlmostEqual(unfloored["final_trust"]["noisy_sensor"], 0.0, places=6)
        self.assertGreater(floored["metrics"]["trust_spread"], 0.70)
        self.assertGreaterEqual(floored["deployment_brier"]["persistent_evidential"], 0.0)

    def test_copy_isolation_and_invalid_inputs(self):
        episodes = uc2.build_sensor_stream(seed=7, calibration_episodes=3, deployment_episodes=4)
        init = {name: 0.5 for name in episodes[0].panel}
        init_copy = dict(init)
        res1 = uc2.run_trust_calibration_stream(episodes, initial_trust=init)
        self.assertEqual(init, init_copy)

        res1_snapshot = deepcopy(res1)
        res1["final_trust"]["laser_vibrometer"] = -5.0
        res1["episodes"][0]["trust_after"]["rpm_heuristic"] = 99.0
        res2 = uc2.run_trust_calibration_stream(episodes, initial_trust=init)
        self.assertEqual(res2, res1_snapshot)

        # Negative / malformed inputs must raise ValueError (never AttributeError/TypeError).
        with self.assertRaises(ValueError):
            uc2.run_trust_calibration_stream([])
        with self.assertRaises(ValueError):
            uc2.run_trust_calibration_stream((e for e in episodes))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            uc2.run_trust_calibration_stream({"ep": episodes[0]})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            uc2.run_trust_calibration_stream(42)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            uc2.run_trust_calibration_stream(["not_an_episode"])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            uc2.run_trust_calibration_stream([
                uc2.MonitoringEpisode("   ", "calibration", "nominal", episodes[0].panel)
            ])
        with self.assertRaises(ValueError):
            uc2.run_trust_calibration_stream([
                uc2.MonitoringEpisode(["bad"], "calibration", "nominal", episodes[0].panel)  # type: ignore[arg-type]
            ])
        with self.assertRaises(ValueError):
            uc2.run_trust_calibration_stream(episodes, rounds_per_episode=0)
        with self.assertRaises(ValueError):
            uc2.run_trust_calibration_stream(episodes, rounds_per_episode=True)
        with self.assertRaises(ValueError):
            uc2.run_trust_calibration_stream(episodes, trust_floor=-0.05)
        with self.assertRaises(ValueError):
            uc2.run_trust_calibration_stream(episodes, trust_floor=1.2)
        with self.assertRaises(ValueError):
            uc2.build_sensor_stream(seed=True)
        with self.assertRaises(ValueError):
            uc2.build_sensor_stream(calibration_episodes=0)
        with self.assertRaises(ValueError):
            uc2.build_sensor_stream(deployment_episodes=0)
        with self.assertRaises(ValueError):
            uc2.run_trust_calibration_stream([episodes[0], episodes[0]])
        bad_fleet_ep = uc2.MonitoringEpisode(
            episode_id="ep-mismatch",
            phase="calibration",
            true_state="nominal",
            panel={"other_sensor": Opinion(Mass((0.8, 0.0, 0.0)), 0.9)},
        )
        with self.assertRaises(ValueError):
            uc2.run_trust_calibration_stream([episodes[0], bad_fleet_ep])


class ReleaseGateEscalationTests(unittest.TestCase):
    def test_every_gate_branch_independently(self):
        # Branch 1: high_ignorance ONLY (K=0, no dissenters).
        weak_panel = {
            "a": Opinion(Mass((0.72, 0.0, 0.0)), 0.30),
            "b": Opinion(Mass((0.72, 0.0, 0.0)), 0.30),
        }
        r_ign = uc3.evaluate_release_candidate(weak_panel, rounds=2, max_ignorance=0.35, max_conflict=0.95)
        self.assertEqual(r_ign["decision"], uc3.MANUAL_REVIEW_ACTION)
        self.assertEqual(r_ign["reason"], "high_ignorance")
        r_ign_pass = uc3.evaluate_release_candidate(
            weak_panel, rounds=2, max_ignorance=0.95, max_conflict=0.95, min_confidence=0.40
        )
        self.assertEqual(r_ign_pass["decision"], "promote")

        # Branch 2: high_conflict ONLY (ignorance <= 0.35, conflict > 0.70).
        conflict_panel = {
            "canary": Opinion(Mass((0.95, 0.0, 0.0)), 0.93),
            "replay": Opinion(Mass((0.0, 0.0, 0.95)), 0.90),
        }
        r_conf = uc3.evaluate_release_candidate(
            conflict_panel, rounds=3, max_ignorance=0.35, max_conflict=0.70, min_confidence=0.40
        )
        self.assertEqual(r_conf["decision"], uc3.MANUAL_REVIEW_ACTION)
        self.assertEqual(r_conf["reason"], "high_conflict")
        self.assertGreater(r_conf["conflict_mass"], 0.70)
        r_conf_pass = uc3.evaluate_release_candidate(
            conflict_panel,
            rounds=3,
            max_ignorance=0.35,
            max_conflict=0.99,
            min_confidence=0.40,
            dissent_quality_threshold=1.0,
        )
        self.assertEqual(r_conf_pass["decision"], "promote")

        # Branch 3A: high_quality_dissent with single opposing alternative.
        dissent_panel = {
            "canary_latency_probe": Opinion(Mass((0.86, 0.0, 0.0)), 0.88),
            "shadow_replay_judge": Opinion(Mass((0.84, 0.0, 0.0)), 0.86),
            "security_audit": Opinion(Mass((0.0, 0.0, 0.60)), 0.84),
        }
        r_diss = uc3.evaluate_release_candidate(
            dissent_panel,
            rounds=3,
            max_ignorance=0.35,
            max_conflict=0.70,
            min_confidence=0.60,
            dissent_quality_threshold=0.80,
        )
        self.assertEqual(r_diss["decision"], uc3.MANUAL_REVIEW_ACTION)
        self.assertEqual(r_diss["reason"], "high_quality_dissent")
        self.assertEqual(r_diss["blocking_dissenters"], ["security_audit"])
        self.assertLessEqual(r_diss["ignorance"], 0.35)
        self.assertLessEqual(r_diss["conflict_mass"], 0.70)
        self.assertGreaterEqual(r_diss["probabilities"]["promote"], 0.60)
        # Raising dissent_quality_threshold above security_audit's quality removes the veto.
        r_diss_off = uc3.evaluate_release_candidate(
            dissent_panel,
            rounds=3,
            max_ignorance=0.35,
            max_conflict=0.70,
            min_confidence=0.60,
            dissent_quality_threshold=0.90,
        )
        self.assertEqual(r_diss_off["decision"], "promote")
        self.assertEqual(r_diss_off["reason"], "confident_gate_decision")

        # Branch 3B: Symmetric split-mass high-quality dissent (0.0, 0.30, 0.30) MUST also trigger veto.
        split_dissent_panel = {
            "canary_latency_probe": Opinion(Mass((0.86, 0.0, 0.0)), 0.88),
            "shadow_replay_judge": Opinion(Mass((0.84, 0.0, 0.0)), 0.86),
            "security_audit": Opinion(Mass((0.0, 0.30, 0.30)), 0.85),
        }
        r_split = uc3.evaluate_release_candidate(
            split_dissent_panel,
            rounds=3,
            max_ignorance=0.35,
            max_conflict=0.70,
            min_confidence=0.60,
            dissent_quality_threshold=0.80,
        )
        self.assertEqual(r_split["decision"], uc3.MANUAL_REVIEW_ACTION)
        self.assertEqual(r_split["reason"], "high_quality_dissent")
        self.assertEqual(r_split["blocking_dissenters"], ["security_audit"])

        # Branch 3C (gain_bits gate): high-quality non-promote agent with gain_bits >= 0 MUST NOT veto.
        # Case i: zero-trust discredited verifier (gain_bits == 0.0).
        r_zero_trust = uc3.evaluate_release_candidate(
            dissent_panel,
            rounds=1,
            initial_trust={"canary_latency_probe": 0.9, "shadow_replay_judge": 0.9, "security_audit": 0.0},
            max_ignorance=0.35,
            max_conflict=0.70,
            min_confidence=0.60,
            dissent_quality_threshold=0.80,
        )
        self.assertEqual(r_zero_trust["decision"], "promote")
        self.assertEqual(r_zero_trust["reason"], "confident_gate_decision")
        self.assertEqual(r_zero_trust["blocking_dissenters"], [])

        # Case ii: default-trust hedged verifier whose top singleton is canary_hold (0.42 > 0.41)
        # yet reduces joint entropy (gain_bits > 0) MUST NOT veto promotion.
        hedged_pos_gain_panel = {
            "canary_latency_probe": Opinion(Mass((0.86, 0.0, 0.0)), 0.88),
            "shadow_replay_judge": Opinion(Mass((0.84, 0.0, 0.0)), 0.86),
            "hedged_verifier": Opinion(Mass((0.41, 0.42, 0.0)), 0.90),
        }
        r_pos_gain = uc3.evaluate_release_candidate(
            hedged_pos_gain_panel,
            rounds=1,
            max_ignorance=0.35,
            max_conflict=0.70,
            min_confidence=0.60,
            dissent_quality_threshold=0.80,
        )
        hedged_attr = next(row for row in r_pos_gain["attribution"] if row["agent"] == "hedged_verifier")
        self.assertGreater(hedged_attr["gain_bits"], 0.0)
        self.assertFalse(hedged_attr["blocking_dissent"])
        self.assertEqual(r_pos_gain["decision"], "promote")
        self.assertEqual(r_pos_gain["blocking_dissenters"], [])

        # Branch 3D (opposing-mass guard): high-quality negative-gain verifier whose top singleton
        # STILL favors promote (0.46 > 0.42) MUST NOT trigger a blocking dissent veto.
        cautious_promote_panel = {
            "canary_latency_probe": Opinion(Mass((0.92, 0.0, 0.0)), 0.92),
            "shadow_replay_judge": Opinion(Mass((0.90, 0.0, 0.0)), 0.90),
            "cautious_promoter": Opinion(Mass((0.46, 0.42, 0.0)), 0.90),
        }
        r_cautious = uc3.evaluate_release_candidate(
            cautious_promote_panel,
            rounds=3,
            max_ignorance=0.35,
            max_conflict=0.70,
            min_confidence=0.60,
            dissent_quality_threshold=0.80,
        )
        cautious_attr = next(row for row in r_cautious["attribution"] if row["agent"] == "cautious_promoter")
        self.assertLess(cautious_attr["gain_bits"], 0.0)
        self.assertFalse(cautious_attr["blocking_dissent"])
        self.assertEqual(r_cautious["blocking_dissenters"], [])
        self.assertEqual(r_cautious["decision"], "promote")
        self.assertEqual(r_cautious["reason"], "confident_gate_decision")

        # Equal top mass on promote vs canary_hold (0.30 vs 0.30) also does NOT strictly oppose promote.
        tied_promote_panel = {
            "canary_latency_probe": Opinion(Mass((0.92, 0.0, 0.0)), 0.92),
            "shadow_replay_judge": Opinion(Mass((0.90, 0.0, 0.0)), 0.90),
            "ambivalent_verifier": Opinion(Mass((0.30, 0.30, 0.0)), 0.90),
        }
        r_ambiv = uc3.evaluate_release_candidate(
            tied_promote_panel,
            rounds=3,
            max_ignorance=0.35,
            max_conflict=0.70,
            min_confidence=0.60,
            dissent_quality_threshold=0.80,
        )
        self.assertEqual(r_ambiv["blocking_dissenters"], [])
        self.assertEqual(r_ambiv["decision"], "promote")

        # High-quality dissenter favoring promote must NOT block rollback AND blocking_dissenters must be [].
        rollback_dissent_panel = {
            "canary_latency_probe": Opinion(Mass((0.0, 0.0, 0.88)), 0.88),
            "shadow_replay_judge": Opinion(Mass((0.0, 0.0, 0.86)), 0.86),
            "error_budget_watch": Opinion(Mass((0.0, 0.0, 0.80)), 0.80),
            "static_sec_audit": Opinion(Mass((0.60, 0.0, 0.0)), 0.95),
        }
        r_rb = uc3.evaluate_release_candidate(
            rollback_dissent_panel,
            rounds=3,
            max_ignorance=0.35,
            max_conflict=0.70,
            min_confidence=0.60,
            dissent_quality_threshold=0.80,
        )
        self.assertEqual(r_rb["decision"], "rollback")
        self.assertEqual(r_rb["reason"], "confident_gate_decision")
        self.assertEqual(r_rb["blocking_dissenters"], [])
        self.assertTrue(all(not row["blocking_dissent"] for row in r_rb["attribution"]))

        # Confident canary_hold decision path must work cleanly and return empty blocking_dissenters.
        canary_panel = {
            "lint_check": Opinion(Mass((0.82, 0.04, 0.0)), 0.58),
            "unit_cache": Opinion(Mass((0.82, 0.04, 0.0)), 0.58),
            "canary_latency_probe": Opinion(Mass((0.0, 0.90, 0.03)), 0.92),
            "error_budget_watch": Opinion(Mass((0.0, 0.82, 0.05)), 0.86),
        }
        r_canary = uc3.evaluate_release_candidate(canary_panel, rounds=3)
        self.assertEqual(r_canary["decision"], "canary_hold")
        self.assertEqual(r_canary["reason"], "confident_gate_decision")
        self.assertEqual(r_canary["blocking_dissenters"], [])

        # Branch 4: tie ONLY.
        tie_panel = {
            "a": Opinion(Mass((0.50, 0.0, 0.0)), 0.90),
            "b": Opinion(Mass((0.0, 0.0, 0.50)), 0.90),
        }
        r_tie = uc3.evaluate_release_candidate(
            tie_panel, rounds=2, max_ignorance=0.95, max_conflict=0.95, min_confidence=0.20
        )
        self.assertEqual(r_tie["decision"], uc3.MANUAL_REVIEW_ACTION)
        self.assertEqual(r_tie["reason"], "tie")

        # Branch 5: low_confidence ONLY.
        diffuse_panel = {
            "a": Opinion(Mass((0.45, 0.35, 0.05)), 0.92),
            "b": Opinion(Mass((0.45, 0.35, 0.05)), 0.92),
        }
        r_low = uc3.evaluate_release_candidate(
            diffuse_panel, rounds=2, max_ignorance=0.95, max_conflict=0.95, min_confidence=0.75
        )
        self.assertEqual(r_low["decision"], uc3.MANUAL_REVIEW_ACTION)
        self.assertEqual(r_low["reason"], "low_confidence")
        r_low_pass = uc3.evaluate_release_candidate(
            diffuse_panel, rounds=2, max_ignorance=0.95, max_conflict=0.95, min_confidence=0.40
        )
        self.assertGreaterEqual(r_low["probabilities"]["promote"], 0.40)
        self.assertLess(r_low["probabilities"]["promote"], 0.75)
        self.assertEqual(r_low_pass["decision"], "promote")

        # Attribution must be sorted by ascending gain_bits then agent name.
        gains = [(row["gain_bits"], row["agent"]) for row in r_diss["attribution"]]
        self.assertEqual(gains, sorted(gains))

    def test_multi_round_hidden_regression_flips_to_rollback(self):
        panel = {
            "lint_check": Opinion(Mass((0.88, 0.0, 0.0)), 0.60),
            "unit_cache": Opinion(Mass((0.88, 0.0, 0.0)), 0.60),
            "synthetic_smoke": Opinion(Mass((0.86, 0.0, 0.0)), 0.60),
            "build_heuristic": Opinion(Mass((0.86, 0.0, 0.0)), 0.60),
            "canary_latency_probe": Opinion(Mass((0.0, 0.0, 0.95)), 0.96),
        }
        r1_only = uc3.evaluate_release_candidate(panel, rounds=1)
        r3_full = uc3.evaluate_release_candidate(panel, rounds=3)
        self.assertNotEqual(r1_only["decision"], "rollback")
        self.assertEqual(r3_full["decision"], "rollback")
        self.assertEqual(r3_full["reason"], "confident_gate_decision")
        self.assertEqual(r3_full["blocking_dissenters"], [])

    def test_suite_cost_arithmetic_balanced_outcomes_and_baseline_dominance(self):
        candidates = uc3.build_release_suite(seed=42, scale=1)
        res = uc3.evaluate_release_suite(candidates, rounds=3)
        m = res["metrics"]
        self.assertEqual(m["releases_evaluated"], 18)
        # All three release actions and manual_review must be actively exercised.
        self.assertEqual(res["decision_counts"], {"promote": 5, "canary_hold": 5, "rollback": 4, "manual_review": 4})
        self.assertEqual(m["evidential_catastrophic_promotes"], 0)
        self.assertGreaterEqual(m["best_automated_baseline_catastrophic_promotes"], 4)
        self.assertAlmostEqual(m["evidential_total_cost"], 4.0, places=4)
        self.assertAlmostEqual(m["evidential_mean_cost"], 4.0 / 18.0, places=4)
        # Evidential gate must beat EVERY constant-action and automated baseline.
        self.assertLess(m["evidential_total_cost"], m["always_manual_review_total_cost"])
        self.assertLess(m["evidential_total_cost"], m["always_rollback_total_cost"])
        self.assertLess(m["evidential_total_cost"], m["always_canary_hold_total_cost"])
        self.assertLess(m["evidential_total_cost"], m["always_promote_total_cost"])
        self.assertLess(m["evidential_total_cost"], m["majority_vote_total_cost"])
        self.assertLess(m["evidential_total_cost"], m["quality_weighted_total_cost"])
        self.assertLess(m["evidential_total_cost"], m["highest_quality_total_cost"])
        self.assertAlmostEqual(m["always_rollback_total_cost"], 32.5, places=4)
        self.assertGreaterEqual(m["cost_reduction_vs_best_baseline_pct"], 70.0)
        self.assertLess(m["evidential_escalation_rate"], 0.30)

        # Independently verify exact cost sum matches per-release decisions (including canary_hold row).
        manual_cost = fsum(
            uc3.DEFAULT_COST_MATRIX[row["true_outcome"]][row["evidential_decision"]]
            for row in res["releases"]
        )
        self.assertAlmostEqual(manual_cost, res["total_cost"]["evidential_gate"], places=6)

        # Custom cost matrix test covering canary_hold cost row and immutability check.
        custom = deepcopy(uc3.DEFAULT_COST_MATRIX)
        custom["rollback"]["manual_review"] = 2.0
        custom["canary_hold"]["manual_review"] = 3.0
        custom_before = deepcopy(custom)
        res_custom = uc3.evaluate_release_suite(candidates, rounds=3, cost_matrix=custom)
        self.assertEqual(custom, custom_before)
        # 3 rollback manual_reviews * 2.0 + 1 canary_hold manual_review * 3.0 = 9.0.
        self.assertAlmostEqual(res_custom["total_cost"]["evidential_gate"], 9.0, places=4)

    def test_copy_isolation_and_invalid_inputs(self):
        panel = {"a": Opinion(Mass((0.9, 0.0, 0.0)), 0.9)}
        init = {"a": 0.5}
        r1 = uc3.evaluate_release_candidate(panel, initial_trust=init)
        snap = deepcopy(r1)
        r1["probabilities"]["promote"] = -1.0
        r1["attribution"][0]["gain_bits"] = 999.0
        r2 = uc3.evaluate_release_candidate(panel, initial_trust=init)
        self.assertEqual(r2, snap)

        with self.assertRaises(ValueError):
            uc3.evaluate_release_candidate(panel, actions=("canary_hold", "rollback"))
        with self.assertRaises(ValueError):
            uc3.evaluate_release_candidate({})
        with self.assertRaises(ValueError):
            uc3.evaluate_release_candidate(panel, rounds=0)
        with self.assertRaises(ValueError):
            uc3.evaluate_release_candidate(panel, max_ignorance=-0.1)
        with self.assertRaises(ValueError):
            uc3.evaluate_release_candidate(panel, max_conflict=1.5)
        with self.assertRaises(ValueError):
            uc3.evaluate_release_candidate(panel, dissent_quality_threshold=float("inf"))
        with self.assertRaises(ValueError):
            uc3.evaluate_release_suite([])
        with self.assertRaises(ValueError):
            uc3.evaluate_release_suite((c for c in uc3.build_release_suite(42)))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            uc3.evaluate_release_suite({"k": 1})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            uc3.evaluate_release_suite(99)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            uc3.evaluate_release_suite([uc3.ReleaseCandidate("   ", "s", "promote", panel)])
        with self.assertRaises(ValueError):
            uc3.evaluate_release_suite([uc3.ReleaseCandidate(["bad"], "s", "promote", panel)])  # type: ignore[arg-type]
        bad_cost = deepcopy(uc3.DEFAULT_COST_MATRIX)
        bad_cost["rollback"]["promote"] = -1.0
        with self.assertRaises(ValueError):
            uc3.evaluate_release_suite(uc3.build_release_suite(42), cost_matrix=bad_cost)
        missing_cost = deepcopy(uc3.DEFAULT_COST_MATRIX)
        del missing_cost["rollback"]["manual_review"]
        with self.assertRaises(ValueError):
            uc3.evaluate_release_suite(uc3.build_release_suite(42), cost_matrix=missing_cost)


class CliAndBenchmarkTests(unittest.TestCase):
    def test_registry_and_use_cases_cli_determinism(self):
        slugs = list_use_case_slugs()
        self.assertEqual(
            slugs,
            [
                "incident_root_cause_triage",
                "sensor_trust_calibration",
                "release_gate_escalation",
            ],
        )
        with self.assertRaises(ValueError):
            get_use_case_runner("does_not_exist")
        with self.assertRaises(ValueError):
            get_use_case_runner(["incident_root_cause_triage"])  # type: ignore[arg-type]
        direct = run_all_use_cases(seed=42)
        self.assertEqual(len(direct["use_cases"]), 3)

        p1 = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-m", "use_cases", "--json", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_offline_env(PYTHONHASHSEED="1"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        p2 = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-m", "use_cases", "--json", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_offline_env(PYTHONHASHSEED="42"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(p1.returncode, 0, p1.stderr)
        self.assertEqual(p2.returncode, 0, p2.stderr)
        self.assertEqual(p1.stderr, "")
        self.assertEqual(p2.stderr, "")
        self.assertEqual(p1.stdout, p2.stdout)
        parsed = json.loads(p1.stdout)
        self.assertEqual([row["slug"] for row in parsed["use_cases"]], slugs)

        # Single-slug and text output modes.
        p_only = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-m", "use_cases", "--json", "--only", "sensor_trust_calibration"],
            cwd=str(REPO_ROOT),
            env=_offline_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(p_only.returncode, 0, p_only.stderr)
        self.assertEqual(p_only.stderr, "")
        self.assertEqual(len(json.loads(p_only.stdout)["use_cases"]), 1)

        p_txt = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-m", "use_cases"],
            cwd=str(REPO_ROOT),
            env=_offline_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(p_txt.returncode, 0, p_txt.stderr)
        self.assertEqual(p_txt.stderr, "")
        self.assertIn("incident_root_cause_triage", p_txt.stdout)

    def test_benchmarks_cli_zero_warnings_schema_and_hashseed_determinism(self):
        b1 = subprocess.run(
            [
                sys.executable, "-B", "-W", "error", "-m", "benchmarks.bench_use_cases",
                "--json", "--runs", "5", "--seed", "42", "--warmup", "1",
            ],
            cwd=str(REPO_ROOT),
            env=_offline_env(PYTHONHASHSEED="1"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        b2 = subprocess.run(
            [
                sys.executable, "-B", "-W", "error", "-m", "benchmarks.bench_use_cases",
                "--json", "--runs", "5", "--seed", "42", "--warmup", "1",
            ],
            cwd=str(REPO_ROOT),
            env=_offline_env(PYTHONHASHSEED="99"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(b1.returncode, 0, b1.stderr)
        self.assertEqual(b2.returncode, 0, b2.stderr)
        self.assertEqual(b1.stderr, "")
        self.assertEqual(b2.stderr, "")
        data1 = json.loads(b1.stdout)
        data2 = json.loads(b2.stdout)

        self.assertEqual(data1["runs"], 5)
        self.assertEqual(data1["seed"], 42)
        self.assertEqual(data1["timing_scope"], "end_to_end_evaluation_pregenerated_workload")
        self.assertEqual(len(data1["benchmarks"]), 3)
        self.assertEqual(
            [row["slug"] for row in data1["benchmarks"]],
            list_use_case_slugs(),
        )
        for row1, row2 in zip(data1["benchmarks"], data2["benchmarks"], strict=True):
            self.assertGreater(row1["mean_ms"], 0.0)
            self.assertGreater(row1["debate_only_mean_ms"], 0.0)
            self.assertTrue(isfinite(row1["mean_ms"]))
            self.assertGreater(row1["p50_ms"], 0.0)
            self.assertGreaterEqual(row1["p95_ms"], row1["p50_ms"])
            self.assertGreater(row1["ops_per_sec"], 0.0)
            self.assertGreater(row1["peak_memory_kb"], 0.0)
            self.assertEqual(row1["quality_metrics"], row2["quality_metrics"])

        self.assertEqual([s["agents"] for s in data1["scaling_sweep"]], [4, 8, 16, 32])
        for row in data1["scaling_sweep"]:
            self.assertGreater(row["mean_ms"], 0.0)
            self.assertGreaterEqual(row["p95_ms"], row["p50_ms"])
            self.assertGreater(row["peak_memory_kb"], 0.0)

        # Programmatic call under active tracemalloc reports delta peak (not pre-existing heap).
        started_here = not tracemalloc.is_tracing()
        if started_here:
            tracemalloc.start()
        try:
            hold = [bytearray(256 * 1024)]
            prog = run_benchmarks(runs=2, seed=42, warmup=0)
            self.assertEqual(len(hold), 1)
            for row in prog["benchmarks"]:
                self.assertLess(row["peak_memory_kb"], 200.0)
        finally:
            if started_here:
                tracemalloc.stop()

        # Invalid CLI argument rejects non-positive runs cleanly.
        bad = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-m", "benchmarks.bench_use_cases", "--runs", "0"],
            cwd=str(REPO_ROOT),
            env=_offline_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
