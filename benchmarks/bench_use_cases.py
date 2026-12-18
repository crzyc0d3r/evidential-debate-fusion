"""Offline latency, memory, scaling, and quality benchmarks for all use cases.

Measures end-to-end suite evaluation latency (and isolated pure-debate latency)
with ``time.perf_counter()`` on pre-generated deterministic workloads, plus
isolated ``tracemalloc`` peak memory and a panel-size scaling sweep.
"""

from __future__ import annotations

import argparse
import json
from math import ceil, fsum
import random
import sys
import time
import tracemalloc
from typing import Any, Callable

from fusion.masses import Mass
from fusion.trust import Opinion, debate
from use_cases import (
    incident_root_cause_triage,
    release_gate_escalation,
    sensor_trust_calibration,
)
from use_cases._baselines import safe_mass, validate_int


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute a deterministic nearest-rank percentile on a non-empty sorted list."""
    if not sorted_values:
        raise ValueError("cannot compute percentile of empty sample")
    rank = max(1, min(len(sorted_values), ceil((pct / 100.0) * len(sorted_values))))
    return sorted_values[rank - 1]


def _measure_callable(
    fn: Callable[[], dict[str, Any]],
    *,
    runs: int,
    warmup: int,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Measure real wall-clock timings and isolated tracemalloc peak memory."""
    clean_runs = validate_int(runs, "runs", minimum=1)
    clean_warmup = validate_int(warmup, "warmup", minimum=0)

    last_output: dict[str, Any] = {}
    for _ in range(clean_warmup):
        last_output = fn()

    samples_ms: list[float] = []
    for _ in range(clean_runs):
        t0 = time.perf_counter()
        last_output = fn()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(max(dt_ms, 1e-6))

    samples_ms.sort()
    mean_ms = fsum(samples_ms) / clean_runs
    p50_ms = _percentile(samples_ms, 50.0)
    p95_ms = max(p50_ms, _percentile(samples_ms, 95.0))
    ops_per_sec = 1000.0 / mean_ms

    # Measure peak memory outside the timed loop so tracing overhead does not skew latency.
    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        baseline_current, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
        measured_peak = max(0, peak_bytes - baseline_current)
    else:
        tracemalloc.start()
        try:
            fn()
            _, measured_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

    timing = {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "min_ms": round(samples_ms[0], 4),
        "max_ms": round(samples_ms[-1], 4),
        "ops_per_sec": round(ops_per_sec, 2),
        "peak_memory_kb": round(measured_peak / 1024.0, 2),
    }
    return timing, last_output


def _measure_debate_only_ms(
    panels: list[dict[str, Opinion]],
    *,
    rounds: int,
    persistent: bool,
    runs: int,
    warmup: int,
) -> float:
    """Measure pure fusion.trust.debate() latency without baseline comparisons."""
    def _exec() -> dict[str, Any]:
        trust: dict[str, float] | None = None
        for panel in panels:
            if not persistent:
                trust = None
            for _ in range(rounds):
                _, updates = debate(panel, trust)
                if persistent:
                    trust = {k: max(0.05, updates[k].current) for k in sorted(updates)}
                else:
                    trust = {k: updates[k].current for k in sorted(updates)}
        return {}

    timing, _ = _measure_callable(_exec, runs=runs, warmup=warmup)
    return timing["mean_ms"]


def _build_scaling_panel(agent_count: int, seed: int) -> dict[str, Opinion]:
    """Build a deterministic panel of ``agent_count`` agents over 4 choices."""
    rng = random.Random(seed + agent_count * 97)
    panel: dict[str, Opinion] = {}
    for idx in range(agent_count):
        if idx == 0:
            vec = [0.0, round(rng.uniform(0.90, 0.95), 3), 0.0, 0.0]
            quality = round(rng.uniform(0.90, 0.96), 3)
        else:
            vec = [round(rng.uniform(0.75, 0.88), 3), 0.0, 0.0, 0.0]
            quality = round(rng.uniform(0.55, 0.68), 3)
        panel[f"agent_{idx:02d}"] = Opinion(safe_mass(vec), quality)
    return panel


def _run_scaling_sweep(
    *,
    panel_sizes: tuple[int, ...] = (4, 8, 16, 32),
    rounds: int = 3,
    runs: int = 10,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Measure leave-one-out debate() runtime scaling across increasing panel sizes."""
    sweep_results: list[dict[str, Any]] = []
    for n_agents in panel_sizes:
        panel = _build_scaling_panel(n_agents, seed)

        def _exec_panel(p: dict[str, Opinion] = panel) -> dict[str, Any]:
            trust: dict[str, float] | None = None
            joint = Mass((0.0,) * 4)
            for _ in range(rounds):
                joint, updates = debate(p, trust)
                trust = {k: updates[k].current for k in sorted(updates)}
            return {"ignorance": round(joint.ignorance, 6), "entropy_bits": round(joint.entropy(), 6)}

        timing, out = _measure_callable(_exec_panel, runs=runs, warmup=1)
        sweep_results.append(
            {
                "agents": n_agents,
                "rounds": rounds,
                "mean_ms": timing["mean_ms"],
                "p50_ms": timing["p50_ms"],
                "p95_ms": timing["p95_ms"],
                "ops_per_sec": timing["ops_per_sec"],
                "peak_memory_kb": timing["peak_memory_kb"],
                "final_ignorance": out["ignorance"],
                "final_entropy_bits": out["entropy_bits"],
            }
        )
    return sweep_results


def run_benchmarks(
    *,
    runs: int = 25,
    seed: int = 42,
    warmup: int = 2,
) -> dict[str, Any]:
    """Execute offline benchmarks for all practical use cases and panel scaling."""
    clean_runs = validate_int(runs, "runs", minimum=1)
    clean_seed = validate_int(seed, "seed")
    clean_warmup = validate_int(warmup, "warmup", minimum=0)

    # Pre-generate deterministic workloads outside the timed execution loops.
    incident_cases = incident_root_cause_triage.build_incident_suite(seed=clean_seed, scale=1)
    sensor_episodes = sensor_trust_calibration.build_sensor_stream(seed=clean_seed)
    release_candidates = release_gate_escalation.build_release_suite(seed=clean_seed, scale=1)

    workloads: list[tuple[str, int, Callable[[], dict[str, Any]], list[dict[str, Opinion]], int, bool]] = [
        (
            incident_root_cause_triage.SLUG,
            len(incident_cases),
            lambda: incident_root_cause_triage.evaluate_incident_suite(incident_cases, rounds=3),
            [c.panel for c in incident_cases],
            3,
            False,
        ),
        (
            sensor_trust_calibration.SLUG,
            len(sensor_episodes),
            lambda: sensor_trust_calibration.run_trust_calibration_stream(
                sensor_episodes, rounds_per_episode=2
            ),
            [ep.panel for ep in sensor_episodes],
            2,
            True,
        ),
        (
            release_gate_escalation.SLUG,
            len(release_candidates),
            lambda: release_gate_escalation.evaluate_release_suite(release_candidates, rounds=3),
            [c.panel for c in release_candidates],
            3,
            False,
        ),
    ]

    benchmarks: list[dict[str, Any]] = []
    solver_runs = max(3, min(clean_runs, 15))
    for slug, workload_items, runner, panels, rounds, persistent in workloads:
        timing, output = _measure_callable(runner, runs=clean_runs, warmup=clean_warmup)
        debate_only_ms = _measure_debate_only_ms(
            panels,
            rounds=rounds,
            persistent=persistent,
            runs=solver_runs,
            warmup=min(clean_warmup, 1),
        )
        benchmarks.append(
            {
                "slug": slug,
                "runs": clean_runs,
                "workload_items": workload_items,
                "mean_ms": timing["mean_ms"],
                "debate_only_mean_ms": debate_only_ms,
                "p50_ms": timing["p50_ms"],
                "p95_ms": timing["p95_ms"],
                "min_ms": timing["min_ms"],
                "max_ms": timing["max_ms"],
                "ops_per_sec": timing["ops_per_sec"],
                "peak_memory_kb": timing["peak_memory_kb"],
                "quality_metrics": output["metrics"],
            }
        )

    scaling_runs = max(3, min(clean_runs, 15))
    scaling_sweep = _run_scaling_sweep(runs=scaling_runs, seed=clean_seed)

    return {
        "seed": clean_seed,
        "runs": clean_runs,
        "warmup": clean_warmup,
        "timing_scope": "end_to_end_evaluation_pregenerated_workload",
        "benchmarks": benchmarks,
        "scaling_sweep": scaling_sweep,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run offline latency, memory, scaling, and quality benchmarks."
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON benchmark output.")
    parser.add_argument(
        "--runs",
        type=int,
        default=25,
        help="Number of timed iterations per use case (default: 25).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for benchmark workloads (default: 42).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Number of untimed warmup iterations per use case (default: 2).",
    )
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.warmup < 0:
        parser.error("--warmup must be at least 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = run_benchmarks(runs=args.runs, seed=args.seed, warmup=args.warmup)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"Evidential Debate Fusion Benchmarks (seed={report['seed']}, runs={report['runs']})")
        print(f"Timing scope: {report['timing_scope']}\n")
        for row in report["benchmarks"]:
            print(
                f"- {row['slug']:30} mean={row['mean_ms']:7.3f}ms "
                f"(debate={row['debate_only_mean_ms']:6.3f}ms)  "
                f"p50={row['p50_ms']:7.3f}ms  p95={row['p95_ms']:7.3f}ms  "
                f"ops/s={row['ops_per_sec']:8.1f}  peak={row['peak_memory_kb']:6.1f}KB"
            )
        print("\nLeave-one-out debate() scaling sweep (3 rounds, 4 choices):")
        for s in report["scaling_sweep"]:
            print(
                f"  N={s['agents']:2d} agents: mean={s['mean_ms']:7.3f}ms  "
                f"p95={s['p95_ms']:7.3f}ms  peak={s['peak_memory_kb']:6.1f}KB"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
