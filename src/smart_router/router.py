"""Smart LLM Router cascade orchestrator (Pre-Router Gate -> Layer 1 -> Layer 2 -> Layer 3)."""

from __future__ import annotations

import dataclasses
import time
import uuid

from smart_router.config import load_config
from smart_router.contracts import (
    CostBreakdown,
    DecisionAction,
    LayerTrace,
    ProviderType,
    RouteLayer,
    RouteResponse,
    RuntimeConfig,
)
from smart_router.guardrails.security_gate import detect_prompt_injection, redact_pii
from smart_router.layers.fast_path import evaluate_fast_path
from smart_router.layers.llm_provider import get_layer3_provider
from smart_router.layers.typed_gate import TypedGateClassifier
from smart_router.observability.telemetry import TelemetryStore


class SmartLLMRouter:
    """Three-tier cascade AI router with deterministic security gate and SQLite telemetry."""

    BASELINE_OUTPUT_TOKENS = 220
    BASELINE_LATENCY_MS = 850.0

    def __init__(self, config: RuntimeConfig | None = None) -> None:
        self.config = config or load_config()
        self.classifier = TypedGateClassifier(self.config.training_intents_path)
        self.telemetry = TelemetryStore(self.config.trace_db_path)

    def _compute_cost(
        self,
        prompt: str,
        final_layer: RouteLayer,
        actual_latency_ms: float,
        output_tokens: int = 0,
    ) -> CostBreakdown:
        in_tokens = max(1, len(prompt) // 4)
        in_rate = self.config.llm_input_cost_per_1m / 1_000_000.0
        out_rate = self.config.llm_output_cost_per_1m / 1_000_000.0

        baseline_cost = (in_tokens * in_rate) + (self.BASELINE_OUTPUT_TOKENS * out_rate)
        if final_layer == RouteLayer.LAYER_3_LLM:
            actual_cost = (in_tokens * in_rate) + (output_tokens * out_rate)
        else:
            actual_cost = 0.0

        saved_cost = max(0.0, baseline_cost - actual_cost)
        savings_pct = (saved_cost / baseline_cost * 100.0) if baseline_cost > 0 else 100.0
        latency_saved = max(0.0, self.BASELINE_LATENCY_MS - actual_latency_ms)

        return CostBreakdown(
            actual_cost_usd=round(actual_cost, 8),
            baseline_llm_cost_usd=round(baseline_cost, 8),
            saved_cost_usd=round(saved_cost, 8),
            savings_pct=round(savings_pct, 2),
            input_tokens=in_tokens if final_layer == RouteLayer.LAYER_3_LLM else 0,
            output_tokens=output_tokens if final_layer == RouteLayer.LAYER_3_LLM else 0,
            actual_latency_ms=round(actual_latency_ms, 3),
            baseline_latency_ms=self.BASELINE_LATENCY_MS,
            latency_saved_ms=round(latency_saved, 3),
        )

    def route(
        self,
        prompt: str,
        provider_override: str | None = None,
        confidence_threshold_override: float | None = None,
    ) -> RouteResponse:
        """Route an incoming prompt through Security Gate -> Layer 1 -> Layer 2 -> Layer 3."""
        started = time.perf_counter()
        trace_id = f"rt_{uuid.uuid4().hex[:12]}"

        effective_config = dataclasses.replace(
            self.config,
            provider=(
                ProviderType.from_str(provider_override)
                if provider_override is not None
                else self.config.provider
            ),
            confidence_threshold=(
                float(confidence_threshold_override)
                if confidence_threshold_override is not None
                else self.config.confidence_threshold
            ),
        )
        traces: list[LayerTrace] = []

        # 0. Pre-Router Security Gate & PII Redaction
        t0 = time.perf_counter()
        sec_res = detect_prompt_injection(prompt)
        sanitized_prompt, pii_types = redact_pii(prompt)
        pii_redacted = len(pii_types) > 0
        t1 = time.perf_counter()

        if sec_res.blocked:
            sec_ms = round((t1 - t0) * 1000.0, 3)
            traces.append(
                LayerTrace(
                    layer=RouteLayer.BLOCKED,
                    action=DecisionAction.BLOCK,
                    status="blocked",
                    latency_ms=sec_ms,
                    summary=sec_res.reason or "Blocked by pre-router security gate.",
                    metadata={"matched_rules": sec_res.matched_rules},
                )
            )
            total_ms = round((time.perf_counter() - started) * 1000.0, 3)
            response = RouteResponse(
                trace_id=trace_id,
                prompt=prompt,
                sanitized_prompt=sanitized_prompt,
                pii_redacted=pii_redacted,
                final_layer=RouteLayer.BLOCKED,
                action=DecisionAction.BLOCK,
                intent="security_block",
                answer=(
                    "Solicitacao bloqueada pelo guardrail deterministico de seguranca. "
                    f"Motivo: {sec_res.reason}"
                ),
                cost=self._compute_cost(prompt, RouteLayer.BLOCKED, total_ms, 0),
                traces=traces,
                total_latency_ms=total_ms,
                blocked=True,
                block_reason=sec_res.reason,
            )
            self.telemetry.log_run(response)
            return response

        # 1. Layer 1 Deterministic Fast-Path
        t_fp0 = time.perf_counter()
        fp_match = evaluate_fast_path(sanitized_prompt, pii_types)
        t_fp1 = time.perf_counter()
        fp_ms = round((t_fp1 - t_fp0) * 1000.0, 3)

        if fp_match.matched:
            traces.append(
                LayerTrace(
                    layer=RouteLayer.LAYER_1_DETERMINISTIC,
                    action=DecisionAction.FAST_PATH,
                    status="resolved",
                    latency_ms=fp_ms,
                    summary=f"Resolved deterministically via rule '{fp_match.rule_id}' -> intent '{fp_match.intent}'.",
                    metadata={
                        "rule_id": fp_match.rule_id,
                        "pii_redacted": pii_redacted,
                        "pii_types": pii_types,
                    },
                )
            )
            total_ms = round((time.perf_counter() - started) * 1000.0, 3)
            response = RouteResponse(
                trace_id=trace_id,
                prompt=prompt,
                sanitized_prompt=sanitized_prompt,
                pii_redacted=pii_redacted,
                final_layer=RouteLayer.LAYER_1_DETERMINISTIC,
                action=DecisionAction.FAST_PATH,
                intent=fp_match.intent,
                answer=fp_match.answer,
                cost=self._compute_cost(prompt, RouteLayer.LAYER_1_DETERMINISTIC, total_ms, 0),
                traces=traces,
                total_latency_ms=total_ms,
            )
            self.telemetry.log_run(response)
            return response

        traces.append(
            LayerTrace(
                layer=RouteLayer.LAYER_1_DETERMINISTIC,
                action=DecisionAction.FAST_PATH,
                status="pass_through",
                latency_ms=fp_ms,
                summary="No exact fast-path pattern matched; forwarding to Layer 2 Typed Gate.",
            )
        )

        # 2. Layer 2 Typed Probabilistic Gate (Choice / Score / Escalate)
        t_l2_0 = time.perf_counter()
        choice, signals, escalation = self.classifier.classify(
            sanitized_prompt,
            effective_config,
            confidence_threshold_override=confidence_threshold_override,
        )
        t_l2_1 = time.perf_counter()
        l2_ms = round((t_l2_1 - t_l2_0) * 1000.0, 3)

        if not escalation.should_escalate:
            traces.append(
                LayerTrace(
                    layer=RouteLayer.LAYER_2_TYPED_GATE,
                    action=DecisionAction.CHOICE,
                    status="resolved",
                    latency_ms=l2_ms,
                    summary=(
                        f"Resolved in Layer 2 via Choice '{choice.intent}' "
                        f"(conf={choice.confidence:.2f}, margin={choice.margin:.2f}, "
                        f"complexity={signals.complexity_score:.2f})."
                    ),
                    metadata={
                        "intent": choice.intent,
                        "confidence": choice.confidence,
                        "margin": choice.margin,
                        "complexity_score": signals.complexity_score,
                        "matched_keywords": choice.matched_keywords,
                    },
                )
            )
            answer = self.classifier.get_response_template(choice.intent)
            total_ms = round((time.perf_counter() - started) * 1000.0, 3)
            response = RouteResponse(
                trace_id=trace_id,
                prompt=prompt,
                sanitized_prompt=sanitized_prompt,
                pii_redacted=pii_redacted,
                final_layer=RouteLayer.LAYER_2_TYPED_GATE,
                action=DecisionAction.CHOICE,
                intent=choice.intent,
                answer=answer,
                choice=choice,
                signals=signals,
                escalation=escalation,
                cost=self._compute_cost(prompt, RouteLayer.LAYER_2_TYPED_GATE, total_ms, 0),
                traces=traces,
                total_latency_ms=total_ms,
            )
            self.telemetry.log_run(response)
            return response

        traces.append(
            LayerTrace(
                layer=RouteLayer.LAYER_2_TYPED_GATE,
                action=DecisionAction.ESCALATE,
                status="escalated",
                latency_ms=l2_ms,
                summary=f"Escalating '{choice.intent}' to Layer 3 ({effective_config.provider.value}): {escalation.reason}",
                metadata={
                    "intent": choice.intent,
                    "confidence": choice.confidence,
                    "complexity_score": signals.complexity_score,
                    "ood_detected": signals.ood_detected,
                    "reason": escalation.reason,
                },
            )
        )

        # 3. Layer 3 Selective Generative LLM Escalation
        t_l3_0 = time.perf_counter()
        provider = get_layer3_provider(effective_config.provider, effective_config)
        try:
            answer, out_tokens = provider.generate(sanitized_prompt, choice, signals)
            l3_status = "resolved"
        except Exception as exc:
            # Safe degradation note if external provider fails or key missing
            answer = (
                f"Falha ao acionar provedor '{effective_config.provider.value}' na Camada 3: {exc}"
            )
            out_tokens = 0
            l3_status = "error"
        t_l3_1 = time.perf_counter()
        l3_ms = round((t_l3_1 - t_l3_0) * 1000.0, 3)

        traces.append(
            LayerTrace(
                layer=RouteLayer.LAYER_3_LLM,
                action=DecisionAction.ESCALATE,
                status=l3_status,
                latency_ms=l3_ms,
                summary=(
                    f"Provider={effective_config.provider.value} model={escalation.model} "
                    f"output_tokens={out_tokens}"
                ),
                metadata={
                    "provider": effective_config.provider.value,
                    "model": escalation.model,
                    "output_tokens": out_tokens,
                },
            )
        )

        total_ms = round((time.perf_counter() - started) * 1000.0, 3)
        response = RouteResponse(
            trace_id=trace_id,
            prompt=prompt,
            sanitized_prompt=sanitized_prompt,
            pii_redacted=pii_redacted,
            final_layer=RouteLayer.LAYER_3_LLM,
            action=DecisionAction.ESCALATE,
            intent=choice.intent,
            answer=answer,
            choice=choice,
            signals=signals,
            escalation=escalation,
            cost=self._compute_cost(prompt, RouteLayer.LAYER_3_LLM, total_ms, out_tokens),
            traces=traces,
            total_latency_ms=total_ms,
        )
        self.telemetry.log_run(response)
        return response
