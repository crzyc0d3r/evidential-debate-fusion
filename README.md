# Evidential debate fusion

Two sources say an item is available. A fresh count finds none. The first ballot favors the majority, yet the physical count has stronger evidence. This small Python model shows how retaining uncertainty and rewarding well-supported disagreement can change a second ballot.

## Run the example

Use Python 3.11 or later from this directory. No packages or keys are required.

```sh
python -m fusion
python -m unittest discover -s tests -v
```

The offline fixture assigns two older reports quality 0.65 and the count quality 1.00. Each agent starts with trust 0.50. The scan increases disagreement on the first pass, so its trust rises to 0.90. Support for “sold out” moves from 0.484 to 0.827 across two rounds. Ground truth is displayed for comparison and never enters the calculation.

## How a round works

1. Each agent assigns nonnegative confidence to the same ordered alternatives. Any unassigned mass represents ignorance. Multiply each confidence by trust and evidence quality, moving the discounted mass back to ignorance.
2. Intersect each pair of focal sets. Normalize surviving terms by their sum, equal to one minus the conflicting mass. Total conflict gives complete ignorance. This fallback can make the fold order matter, so agents are ordered by name.
3. Divide ignorance equally among alternatives and add their singleton masses. These probabilities sum to one. The separately printed ignorance mass is already included.
4. Measure each agent’s information gain in bits as $`G_i = H_{-i} - H`$, where $`H_{-i}`$ is the Shannon entropy without agent $`i`$ and $`H`$ is the entropy with all agents. Treat $`|G_i| \le 10^{-12}`$ as zero. Apply the adjustments below simultaneously and clip trust to $`[0,1]`$.

| Condition | Trust change |
| --- | ---: |
| Positive gain | +0.05 |
| Negative gain with quality at least 0.80 | +0.40 |
| Any other case | -0.05 |

![Agent trust discounts each opinion. Entropy differences from leave-one-out fusion update trust for the next ballot.](docs/architecture.svg)

The synthetic panel reuses the same opinions across rounds to isolate trust changes. A reduction in uncertainty does not guarantee a correct answer. Correlated sources and a poor judge can reinforce mistakes. These numbers illustrate the aggregation method and do not reproduce a benchmark.

## Optional online referee

To request live ratings, supply `OPENAI_API_KEY` through your environment and run `python -m fusion --live`. You can set `OPENAI_MODEL` to override the default `gpt-4.1-mini`. This sends the three fictional statements to the [OpenAI Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create) and may incur charges. Results can vary. A failed or invalid rating stops the live run. Omit the flag to use fixed scores even when credentials are available.

## Practical Use Cases

Three offline operational use cases in `use_cases/` apply `fusion.masses` and `fusion.trust` beyond the two-option inventory fixture and compare evidential debate against stateless baselines (unweighted majority vote, quality-weighted pignistic average, and highest-quality single-agent argmax):

1. **Multi-Round Production Incident Root-Cause Triage (`use_cases/incident_root_cause_triage.py`)**: Arbitrates correlated legacy alerts against direct diagnostic probes across four mutually exclusive failure modes (`database_lock`, `bad_deploy`, `upstream_dns`, `network_partition`) using three rounds of `debate()` and ignorance/conflict-gated `escalate_human` abstention. Across 16 multi-regime incidents (seed 42), evidential debate reaches 100.0% accuracy (Brier 0.1126, 100.0% escalation recall) versus 56.25% for majority vote and quality-weighted averaging and 43.75% for highest-quality argmax.
2. **Cross-Episode Persistent Sensor Trust Calibration (`use_cases/sensor_trust_calibration.py`)**: Carries leave-one-out trust forward across a stream of 12 sequential machine-health episodes (`nominal`, `bearing_wear`, `thermal_runaway`) with a configurable `trust_floor` (`0.05`). During calibration (`ep-cal-01`..`05`), corroborating calibrated instruments build trust to `1.00` while drifted legacy sensors drop to the `0.05` floor (partially recovering to `0.25` during nominal consensus episodes `ep-dep-06`..`07`), sustaining 100.0% accuracy (Brier 0.0104) during degraded-referee deployment episodes where stateless evidential debate and all single-step baselines fall to 28.57%. As noted above, external referee errors scoring a drifted dissenter at `>= 0.80` can still trigger the trust dissent boost.
3. **Cost-Sensitive Conflict-Aware Release Gate Governance (`use_cases/release_gate_escalation.py`)**: Evaluates 18 balanced CI/CD release candidates (5 `promote`, 6 `canary_hold`, 7 `rollback`) using multi-round `debate()`, exact multi-source Dempster conflict mass, ignorance gating, and leave-one-out `gain_bits` high-quality dissent vetoes (including symmetric split-mass dissent) under an asymmetric outage cost matrix. Total operational cost drops to `4.0` (0 catastrophic false promotions, 22.2% manual escalation rate, deciding 5 `promote`, 5 `canary_hold`, 4 `rollback`, and 4 `manual_review`), outperforming all constant-action baselines (`always_manual_review` `18.0`, `always_rollback` `32.5`, `always_canary_hold` `41.5`, `always_promote` `120.0`) as well as quality-weighted averaging (`58.0`), majority vote (`73.0`), and highest-quality argmax (`78.0`).

Run all three scenarios offline (no API keys required):

```sh
python -m use_cases
python -m use_cases --json --seed 42
python -m use_cases --only incident_root_cause_triage --json
```

## Benchmarks

Run the deterministic offline benchmark suite (wall-clock timing with `time.perf_counter()` on pre-generated workloads, isolated `tracemalloc` peak memory, plus a panel-size scaling sweep of `fusion.trust.debate`):

```sh
python -m benchmarks.bench_use_cases
python -m benchmarks.bench_use_cases --json --runs 25 --seed 42
```

Measured locally on Python 3.13 (Windows, `seed=42`, `runs=25`, `warmup=2`; `timing_scope="end_to_end_evaluation_pregenerated_workload"` covers full pre-generated suite evaluation including baseline comparisons, while `debate_only_mean_ms` and the scaling sweep isolate `fusion.trust.debate` alone):

| Benchmark | Workload | Suite Mean (ms) | Debate-Only (ms) | p50 (ms) | p95 (ms) | Throughput (ops/s) | Peak Memory (KB) | Key Quality Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `incident_root_cause_triage` | 16 incidents, 3 rounds | 7.06 | 3.83 | 7.07 | 7.11 | 141.6 | 14.8 | 100.0% acc vs 56.25% best baseline (Brier 0.1126) |
| `sensor_trust_calibration` | 12 episodes, 2 rounds/ep | 6.01 | 2.48 | 6.00 | 6.07 | 166.5 | 15.9 | 100.0% degraded-referee acc vs 28.57% stateless |
| `release_gate_escalation` | 18 releases, 3 rounds | 7.15 | 3.81 | 7.15 | 7.27 | 139.8 | 13.5 | Cost 4.0 vs 18.0 manual-all / 32.5 rollback-all / 58.0 qwa (0 bad promotes) |

Leave-one-out `debate()` scaling (3 rounds, 4 choices): `0.24 ms` at 4 agents (`2.9 KB`), `0.74 ms` at 8 agents (`5.2 KB`), `2.56 ms` at 16 agents (`10.3 KB`), and `9.45 ms` at 32 agents (`21.0 KB`), matching the expected quadratic leave-one-out combination cost and linear memory footprint. Absolute timings vary by host hardware; all quality metrics are deterministic for a given `--seed`.

## Code map

| File | Responsibility |
| --- | --- |
| `fusion/__init__.py` | Declares the package. |
| `fusion/masses.py` | Validates confidence vectors and implements discounting, combination, probability conversion and entropy. |
| `fusion/trust.py` | Computes counterfactuals from one fixed panel and returns a trace of trust changes. |
| `fusion/referee.py` | Adapts one short evidence statement into a validated rating on explicit request. |
| `fusion/__main__.py` | Supplies the inventory fixture, vote count and round reports. |
| `use_cases/__init__.py` | Exposes the practical use-case registry and combined runner. |
| `use_cases/__main__.py` | Provides the offline CLI entrypoint (`python -m use_cases`). |
| `use_cases/_baselines.py` | Implements input validation, exact multi-source Dempster conflict mass, Brier scoring, and stateless baselines. |
| `use_cases/incident_root_cause_triage.py` | Multi-round incident root-cause triage across correlated alerts, specialist corroboration, and escalation regimes. |
| `use_cases/sensor_trust_calibration.py` | Cross-episode persistent sensor trust calibration under sensor drift and noisy referee quality scoring. |
| `use_cases/release_gate_escalation.py` | Cost-sensitive CI/CD release gate combining ignorance, conflict mass, and leave-one-out dissent vetoes. |
| `benchmarks/__init__.py` | Exposes the offline benchmark runner. |
| `benchmarks/bench_use_cases.py` | Measures latency percentiles, throughput, peak memory, solution quality, and panel-size scaling. |
| `tests/__init__.py` | Enables test discovery. |
| `tests/test_fusion.py` | Checks the mathematics, panel behavior and offline and mocked online paths. |
| `tests/test_use_cases.py` | Checks use-case invariants, escalation triggers, isolation, determinism, CLIs, and benchmarks. |

## Source

[**Beyond Debate Collapse: Evidential Aggregation in Multi-Agent Debate under Epistemic Uncertainty**](https://arxiv.org/abs/2612.15896) describes the representation, aggregation and trust updates in sections 3.2–3.5, with the coefficients in section 4.1 and conflict handling in appendix A.1.
