"""Shared validation, Dempster conflict accounting, and baseline aggregators."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from math import fsum, isfinite
from typing import Any

from fusion.masses import Mass, unit
from fusion.trust import Opinion

TIE_TOLERANCE = 1e-12


def validate_int(value: int, name: str, *, minimum: int | None = None, maximum: int | None = None) -> int:
    """Validate an integer parameter, rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return value


def validate_finite_nonnegative(value: float, name: str) -> float:
    """Validate a finite nonnegative float, rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return float(value)


def validate_choices(choices: Sequence[str]) -> tuple[str, ...]:
    """Validate an ordered tuple of at least two unique non-empty choice labels."""
    if isinstance(choices, (str, bytes)) or not isinstance(choices, Sequence):
        raise ValueError("choices must be a sequence of non-empty strings")
    cleaned: list[str] = []
    seen: set[str] = set()
    for choice in choices:
        if not isinstance(choice, str) or not choice.strip():
            raise ValueError("each choice must be a non-empty string")
        if choice in seen:
            raise ValueError(f"duplicate choice label: {choice!r}")
        seen.add(choice)
        cleaned.append(choice)
    if len(cleaned) < 2:
        raise ValueError("at least two distinct choices are required")
    return tuple(cleaned)


def validate_id(value: Any, name: str) -> str:
    """Validate a non-empty non-whitespace string identifier."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def validate_non_empty_sequence(items: Any, name: str) -> Sequence[Any]:
    """Validate a non-empty Sequence, rejecting strings, bytes, mappings, and generators."""
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence) or not items:
        raise ValueError(f"{name} must be a non-empty sequence")
    return items


def validate_panel(panel: Mapping[str, Opinion], expected_size: int) -> dict[str, Opinion]:
    """Return a clean sorted copy of a panel after validating agent names, types, and frame size."""
    if not isinstance(panel, Mapping) or not panel:
        raise ValueError("panel must be a non-empty mapping of agent name to Opinion")
    for raw_name in panel:
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("agent names must be non-empty strings")
    clean: dict[str, Opinion] = {}
    for name in sorted(panel):
        opinion = panel[name]
        if not isinstance(opinion, Opinion) or not isinstance(opinion.mass, Mass):
            raise ValueError(f"panel[{name!r}] must be an Opinion with a valid Mass")
        if len(opinion.mass.singletons) != expected_size:
            raise ValueError(
                f"panel[{name!r}] frame size {len(opinion.mass.singletons)} "
                f"does not match expected size {expected_size}"
            )
        quality = unit(opinion.quality)
        clean[name] = Opinion(Mass(opinion.mass.singletons), quality)
    return clean


def validate_trust(
    trust: Mapping[str, float] | None,
    agent_names: Iterable[str],
    default: float = 0.5,
) -> dict[str, float]:
    """Validate an optional trust dictionary against exact panel membership."""
    expected_keys = sorted(agent_names)
    default_val = unit(default)
    if trust is None:
        return {name: default_val for name in expected_keys}
    if not isinstance(trust, Mapping):
        raise ValueError("trust must be a mapping from agent name to [0, 1]")
    for key in trust:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("trust keys must be non-empty strings")
    if set(trust.keys()) != set(expected_keys):
        raise ValueError("trust keys must match the panel agent names exactly")
    return {name: unit(trust[name]) for name in expected_keys}


def normalize_probabilities(weights: Sequence[float]) -> tuple[float, ...]:
    """Normalize nonnegative weights into a valid probability tuple with no FP overshoot."""
    size = len(weights)
    if size < 2:
        raise ValueError("probability vector requires at least two entries")
    cleaned = [validate_finite_nonnegative(w, "weight") for w in weights]
    peak_w = max(cleaned)
    if peak_w <= 0.0:
        uniform = 1.0 / size
        probs = [uniform] * size
    else:
        scaled = [w / peak_w for w in cleaned]
        total = fsum(scaled)
        probs = [w / total for w in scaled]

    # Guard against tiny floating-point rounding overshoot/undershoot.
    probs = [min(1.0, max(0.0, p)) for p in probs]
    excess = fsum(probs) - 1.0
    if excess > 0.0:
        peak = max(range(size), key=probs.__getitem__)
        probs[peak] = max(0.0, probs[peak] - excess)
    elif excess < 0.0:
        peak = max(range(size), key=probs.__getitem__)
        probs[peak] = min(1.0, probs[peak] - excess)
    return tuple(probs)


def safe_mass(values: Sequence[float]) -> Mass:
    """Construct a Mass while eliminating sub-ULP rounding overshoot above 1.0."""
    cleaned = [unit(v) for v in values]
    total = fsum(cleaned)
    if total > 1.0:
        if total - 1.0 > 1e-9:
            raise ValueError("singleton mass sum exceeds 1.0")
        peak = max(range(len(cleaned)), key=cleaned.__getitem__)
        cleaned[peak] = max(0.0, cleaned[peak] - (total - 1.0))
    return Mass(tuple(cleaned))


def dempster_conflict_mass(masses: Sequence[Mass], size: int) -> float:
    """Compute exact global Dempster conflict K = 1 - prod(normalizer_t) in [0, 1]."""
    validate_int(size, "size", minimum=2)
    running = Mass((0.0,) * size)
    survival_product = 1.0
    for mass in masses:
        if not isinstance(mass, Mass):
            raise ValueError("each entry in masses must be a Mass instance")
        if len(mass.singletons) != size:
            raise ValueError(f"mass frame size {len(mass.singletons)} != {size}")
        u, v = running.ignorance, mass.ignorance
        survivors = [
            fsum((a * b, a * v, b * u))
            for a, b in zip(running.singletons, mass.singletons, strict=True)
        ]
        normalizer = fsum([*survivors, u * v])
        if normalizer <= 0.0:
            return 1.0
        survival_product *= min(1.0, max(0.0, normalizer))
        running = running.combine(mass)
    conflict = 1.0 - survival_product
    if conflict <= 1e-15:
        return 0.0
    return min(1.0, conflict)


def unique_argmax_index(probs: Sequence[float], *, tol: float = TIE_TOLERANCE) -> int | None:
    """Return index of strict maximum if no other entry lies within `tol`, else None."""
    if not probs:
        return None
    best_val = max(probs)
    winners = [i for i, p in enumerate(probs) if best_val - p <= tol]
    return winners[0] if len(winners) == 1 else None


def brier_score(probs: Sequence[float], target_index: int) -> float:
    """Multi-class Brier score sum_j (p_j - y_j)^2 in [0, 2]."""
    if not probs:
        raise ValueError("probs must be non-empty")
    idx = validate_int(target_index, "target_index", minimum=0, maximum=len(probs) - 1)
    return fsum((p - (1.0 if i == idx else 0.0)) ** 2 for i, p in enumerate(probs))


def majority_vote_probs(panel: Mapping[str, Opinion], size: int) -> tuple[float, ...]:
    """Unweighted vote share across non-vacuous agents with a strict top singleton."""
    clean = validate_panel(panel, size)
    counts = [0.0] * size
    for name in sorted(clean):
        singletons = clean[name].mass.singletons
        if max(singletons) <= 0.0:
            continue
        winner = unique_argmax_index(singletons)
        if winner is not None:
            counts[winner] += 1.0
    return normalize_probabilities(counts)


def quality_weighted_probs(panel: Mapping[str, Opinion], size: int) -> tuple[float, ...]:
    """Single-step quality-weighted average of per-agent pignistic probabilities."""
    clean = validate_panel(panel, size)
    weighted = [0.0] * size
    for name in sorted(clean):
        op = clean[name]
        if op.quality <= 0.0:
            continue
        probs = op.mass.probabilities()
        for idx, p in enumerate(probs):
            weighted[idx] = fsum((weighted[idx], op.quality * p))
    return normalize_probabilities(weighted)


def highest_quality_probs(panel: Mapping[str, Opinion], size: int) -> tuple[float, ...]:
    """Single-step pignistic probability of the highest-quality agent (averaged on ties)."""
    clean = validate_panel(panel, size)
    best_quality = max(op.quality for op in clean.values())
    top_agents = [
        clean[name]
        for name in sorted(clean)
        if best_quality - clean[name].quality <= TIE_TOLERANCE
    ]
    accum = [0.0] * size
    for op in top_agents:
        for idx, p in enumerate(op.mass.probabilities()):
            accum[idx] = fsum((accum[idx], p))
    return normalize_probabilities(accum)
