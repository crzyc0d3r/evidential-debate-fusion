"""Practical operational use cases built on evidential debate fusion."""

from __future__ import annotations

from typing import Any, Callable

from ._baselines import validate_int
from . import incident_root_cause_triage, release_gate_escalation, sensor_trust_calibration

USE_CASE_MODULES: dict[str, Any] = {
    incident_root_cause_triage.SLUG: incident_root_cause_triage,
    sensor_trust_calibration.SLUG: sensor_trust_calibration,
    release_gate_escalation.SLUG: release_gate_escalation,
}


def list_use_case_slugs() -> list[str]:
    """Return ordered list of registered practical use-case slugs."""
    return list(USE_CASE_MODULES.keys())


def get_use_case_runner(slug: str) -> Callable[..., dict[str, Any]]:
    """Return the callable runner for a registered use-case slug."""
    if not isinstance(slug, str) or slug not in USE_CASE_MODULES:
        raise ValueError(f"unknown use case {slug!r}; choose from {list_use_case_slugs()}")
    return USE_CASE_MODULES[slug].run_use_case


def run_all_use_cases(seed: int = 42, *, only: str | None = None) -> dict[str, Any]:
    """Execute all registered use cases (or one selected by slug) deterministically."""
    clean_seed = validate_int(seed, "seed")
    if only is not None:
        runner = get_use_case_runner(only)
        return {"use_cases": [runner(seed=clean_seed)]}
    return {
        "use_cases": [
            module.run_use_case(seed=clean_seed)
            for module in USE_CASE_MODULES.values()
        ]
    }


__all__ = [
    "USE_CASE_MODULES",
    "get_use_case_runner",
    "incident_root_cause_triage",
    "list_use_case_slugs",
    "release_gate_escalation",
    "run_all_use_cases",
    "sensor_trust_calibration",
]
