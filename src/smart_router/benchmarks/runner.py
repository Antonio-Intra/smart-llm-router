"""Workload benchmark runner for Smart LLM Router (40-case cascade validation)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import uuid
from enum import Enum
from pathlib import Path
from typing import Any

from smart_router.config import load_config, resolve_project_path
from smart_router.contracts import (
    BenchmarkCase,
    BenchmarkCaseResult,
    BenchmarkReport,
    ProviderType,
    RouteLayer,
    RuntimeConfig,
)
from smart_router.router import SmartLLMRouter

DEFAULT_WORKLOAD_PATH = "benchmarks/datasets/router_workload_40.json"
DEFAULT_REPORT_PATH = "benchmarks/reports/latest_benchmark.json"


def _to_json_ready(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _to_json_ready(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _to_json_ready(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_json_ready(v) for v in obj]
    return obj


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(pct * len(ordered)) - 1))
    return round(ordered[idx], 3)


def load_benchmark_cases(
    workload_path: str | Path = DEFAULT_WORKLOAD_PATH,
) -> list[BenchmarkCase]:
    """Load labeled workload benchmark cases from JSON."""
    resolved = resolve_project_path(workload_path)
    raw: list[dict[str, Any]] = json.loads(resolved.read_text(encoding="utf-8"))
    return [
        BenchmarkCase(
            id=str(item["id"]),
            category=str(item["category"]),
            prompt=str(item["prompt"]),
            expected_layer=RouteLayer(str(item["expected_layer"])),
            expected_intent=str(item["expected_intent"]),
            description=str(item.get("description", "")),
        )
        for item in raw
    ]


def run_benchmark(
    config: RuntimeConfig | None = None,
    provider_override: str | None = None,
    confidence_threshold_override: float | None = None,
    workload_path: str | Path = DEFAULT_WORKLOAD_PATH,
    report_path: str | Path = DEFAULT_REPORT_PATH,
) -> BenchmarkReport:
    """Execute all benchmark cases through SmartLLMRouter and persist latest_benchmark.json."""
    cfg = config or load_config()
    provider_type = (
        ProviderType.from_str(provider_override)
        if provider_override is not None
        else cfg.provider
    )
    router = SmartLLMRouter(cfg)
    cases = load_benchmark_cases(workload_path)

    results: list[BenchmarkCaseResult] = []
    layer_dist: dict[str, int] = {
        RouteLayer.BLOCKED.value: 0,
        RouteLayer.LAYER_1_DETERMINISTIC.value: 0,
        RouteLayer.LAYER_2_TYPED_GATE.value: 0,
        RouteLayer.LAYER_3_LLM.value: 0,
    }

    for case in cases:
        resp = router.route(
            case.prompt,
            provider_override=provider_type.value,
            confidence_threshold_override=confidence_threshold_override,
        )
        layer_dist[resp.final_layer.value] = layer_dist.get(resp.final_layer.value, 0) + 1

        layer_match = resp.final_layer == case.expected_layer
        intent_match = resp.intent == case.expected_intent
        passed = layer_match and intent_match
        failure_parts: list[str] = []
        if not layer_match:
            failure_parts.append(
                f"layer expected={case.expected_layer.value}, actual={resp.final_layer.value}"
            )
        if not intent_match:
            failure_parts.append(
                f"intent expected={case.expected_intent}, actual={resp.intent}"
            )

        actual_cost = resp.cost.actual_cost_usd if resp.cost else 0.0
        baseline_cost = resp.cost.baseline_llm_cost_usd if resp.cost else 0.0

        results.append(
            BenchmarkCaseResult(
                case_id=case.id,
                category=case.category,
                prompt=case.prompt,
                expected_layer=case.expected_layer,
                actual_layer=resp.final_layer,
                expected_intent=case.expected_intent,
                actual_intent=resp.intent,
                layer_match=layer_match,
                intent_match=intent_match,
                passed=passed,
                latency_ms=round(resp.total_latency_ms, 3),
                actual_cost_usd=actual_cost,
                baseline_cost_usd=baseline_cost,
                failure_reason="; ".join(failure_parts) if failure_parts else None,
            )
        )

    total_cases = len(results)
    passed_cases = sum(1 for r in results if r.passed)
    accuracy_pct = round((passed_cases / total_cases) * 100.0, 2) if total_cases else 0.0
    latencies = [r.latency_ms for r in results]
    avg_latency_ms = round(sum(latencies) / total_cases, 3) if total_cases else 0.0
    p95_latency_ms = _percentile(latencies, 0.95)

    total_actual = round(sum(r.actual_cost_usd for r in results), 8)
    total_baseline = round(sum(r.baseline_cost_usd for r in results), 8)
    total_saved = round(max(0.0, total_baseline - total_actual), 8)
    cost_savings_pct = (
        round((total_saved / total_baseline) * 100.0, 2) if total_baseline > 0 else 0.0
    )

    report = BenchmarkReport(
        run_id=f"bench_{uuid.uuid4().hex[:10]}",
        provider=provider_type,
        total_cases=total_cases,
        passed_cases=passed_cases,
        accuracy_pct=accuracy_pct,
        layer_distribution=layer_dist,
        avg_latency_ms=avg_latency_ms,
        p95_latency_ms=p95_latency_ms,
        total_actual_cost_usd=total_actual,
        total_baseline_cost_usd=total_baseline,
        total_saved_usd=total_saved,
        cost_savings_pct=cost_savings_pct,
        results=results,
    )

    out_path = resolve_project_path(report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(_to_json_ready(report), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Smart LLM Router 40-case workload benchmark.")
    parser.add_argument("--provider", default=None, help="Layer 3 provider override.")
    parser.add_argument("--threshold", type=float, default=None, help="Confidence threshold override.")
    parser.add_argument("--workload", default=DEFAULT_WORKLOAD_PATH, help="Benchmark JSON dataset.")
    parser.add_argument("--output", default=DEFAULT_REPORT_PATH, help="Report output path.")
    args = parser.parse_args()

    report = run_benchmark(
        provider_override=args.provider,
        confidence_threshold_override=args.threshold,
        workload_path=args.workload,
        report_path=args.output,
    )

    print(
        f"Benchmark {report.run_id} | provider={report.provider.value} | "
        f"accuracy={report.passed_cases}/{report.total_cases} ({report.accuracy_pct:.2f}%) | "
        f"cost_savings={report.cost_savings_pct:.2f}% "
        f"(${report.total_actual_cost_usd:.6f} vs ${report.total_baseline_cost_usd:.6f}) | "
        f"avg_lat={report.avg_latency_ms:.2f}ms p95={report.p95_latency_ms:.2f}ms"
    )
    print(f"Layer distribution: {report.layer_distribution}")
    for item in report.results:
        if not item.passed:
            print(f"  [FAIL] {item.case_id}: {item.failure_reason} | prompt='{item.prompt}'")

    if report.passed_cases != report.total_cases:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
