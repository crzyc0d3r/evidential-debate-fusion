"""Offline performance and solution-quality benchmarks for practical use cases."""

from __future__ import annotations

from typing import Any

__all__ = ["run_benchmarks"]


def __getattr__(name: str) -> Any:
    """Lazily expose run_benchmarks without triggering runpy RuntimeWarning on -m."""
    if name == "run_benchmarks":
        from .bench_use_cases import run_benchmarks

        return run_benchmarks
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
