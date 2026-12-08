"""Benchmark runner package for Smart LLM Router."""

from __future__ import annotations

from typing import Any

__all__ = [
    "DEFAULT_REPORT_PATH",
    "DEFAULT_WORKLOAD_PATH",
    "load_benchmark_cases",
    "run_benchmark",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from smart_router.benchmarks import runner

        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
