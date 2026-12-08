"""Cascade routing layers package (Fast-Path, Typed Gate, LLM Providers)."""

from smart_router.layers.fast_path import (
    FAST_PATH_RULES_METADATA,
    FastPathMatch,
    evaluate_fast_path,
)
from smart_router.layers.typed_gate import TypedGateClassifier

__all__ = [
    "FAST_PATH_RULES_METADATA",
    "FastPathMatch",
    "TypedGateClassifier",
    "evaluate_fast_path",
]
