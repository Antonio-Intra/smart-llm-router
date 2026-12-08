"""Typed Python stdlib contracts for Smart LLM Router & Cost/Latency Gate.

Built exclusively with standard-library dataclasses, enums, and typing
for full compatibility with Python 3.15 and zero runtime dependencies.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class ProviderType(str, Enum):
    """Supported Layer 3 generative LLM escalation backends."""

    DEMO = "demo"
    GEMINI = "gemini"
    OPENAI_COMPAT = "openai_compat"
    OLLAMA = "ollama"

    @classmethod
    def from_str(cls, raw: str | None) -> "ProviderType":
        """Parse a provider name safely, defaulting to DEMO when empty."""
        if not raw:
            return cls.DEMO
        normalized = raw.strip().lower()
        for member in cls:
            if member.value == normalized:
                return member
        supported = ", ".join(member.value for member in cls)
        raise ValueError(f"Unsupported provider '{raw}'. Expected one of: {supported}")


class RouteLayer(str, Enum):
    """Cascade execution layer where a request terminated."""

    BLOCKED = "blocked"
    LAYER_1_DETERMINISTIC = "layer_1_deterministic"
    LAYER_2_TYPED_GATE = "layer_2_typed_gate"
    LAYER_3_LLM = "layer_3_llm"


class DecisionAction(str, Enum):
    """Typed action emitted by the router harness."""

    BLOCK = "block"
    FAST_PATH = "fast_path"
    CHOICE = "choice"
    ESCALATE = "escalate"


@dataclass(slots=True)
class RuntimeConfig:
    """Runtime settings loaded from .env variables or explicit overrides."""

    provider: ProviderType = ProviderType.DEMO
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3-flash-preview"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.groq.com/openai/v1"
    openai_model: str = "llama-3.3-70b-versatile"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    confidence_threshold: float = 0.78
    complexity_escalation: float = 0.65
    llm_input_cost_per_1m: float = 0.30
    llm_output_cost_per_1m: float = 2.50
    trace_db_path: str = "data/router_telemetry.db"
    training_intents_path: str = "src/smart_router/data/training_intents.json"
    app_host: str = "127.0.0.1"
    app_port: int = 8081

    @classmethod
    def from_env(cls) -> "RuntimeConfig":
        """Create RuntimeConfig from environment variables matching .env.example."""
        return cls(
            provider=ProviderType.from_str(os.getenv("LLM_PROVIDER", "demo")),
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3-flash-preview"),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1"),
            openai_model=os.getenv("OPENAI_MODEL", "llama-3.3-70b-versatile"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            confidence_threshold=float(os.getenv("ROUTER_CONFIDENCE_THRESHOLD", "0.78")),
            complexity_escalation=float(os.getenv("ROUTER_COMPLEXITY_ESCALATION", "0.65")),
            llm_input_cost_per_1m=float(os.getenv("LLM_INPUT_COST_PER_1M", "0.30")),
            llm_output_cost_per_1m=float(os.getenv("LLM_OUTPUT_COST_PER_1M", "2.50")),
            trace_db_path=os.getenv("ROUTER_TRACE_DB", "data/router_telemetry.db"),
            training_intents_path=os.getenv(
                "ROUTER_TRAINING_INTENTS",
                "src/smart_router/data/training_intents.json",
            ),
            app_host=os.getenv("APP_HOST", "127.0.0.1"),
            app_port=int(os.getenv("APP_PORT", "8081")),
        )


@dataclass(slots=True)
class ChoiceDecision:
    """Typed System-One closed-set intent classification outcome."""

    intent: str
    display_name: str
    requires_llm: bool
    confidence: float
    margin: float
    candidate_scores: dict[str, float] = field(default_factory=dict)
    matched_keywords: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ScoreSignals:
    """Quantitative signals driving the Layer 2 escalation gate."""

    confidence: float
    top_margin: float
    complexity_score: float
    ambiguity_score: float
    ood_detected: bool = False
    token_count: int = 0
    feature_hits: list[str] = field(default_factory=list)


@dataclass(slots=True)
class EscalateDecision:
    """Typed escalation verdict indicating whether Layer 3 LLM is required."""

    should_escalate: bool
    reason: str
    target_layer: RouteLayer
    provider: ProviderType
    model: str = ""


@dataclass(slots=True)
class CostBreakdown:
    """Per-request cost and latency accounting compared to Always-LLM baseline."""

    actual_cost_usd: float
    baseline_llm_cost_usd: float
    saved_cost_usd: float
    savings_pct: float
    input_tokens: int = 0
    output_tokens: int = 0
    actual_latency_ms: float = 0.0
    baseline_latency_ms: float = 850.0
    latency_saved_ms: float = 0.0


@dataclass(slots=True)
class LayerTrace:
    """Observability trace record emitted by each router stage."""

    layer: RouteLayer
    action: DecisionAction
    status: str
    latency_ms: float
    summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@dataclass(slots=True)
class RouteResponse:
    """Complete typed response returned by the Smart LLM Router cascade."""

    trace_id: str
    prompt: str
    sanitized_prompt: str
    pii_redacted: bool
    final_layer: RouteLayer
    action: DecisionAction
    intent: str
    answer: str
    choice: ChoiceDecision | None = None
    signals: ScoreSignals | None = None
    escalation: EscalateDecision | None = None
    cost: CostBreakdown | None = None
    traces: list[LayerTrace] = field(default_factory=list)
    total_latency_ms: float = 0.0
    blocked: bool = False
    block_reason: str | None = None


@dataclass(slots=True)
class BenchmarkCase:
    """Single labeled workload case for router benchmark evaluation."""

    id: str
    category: str
    prompt: str
    expected_layer: RouteLayer
    expected_intent: str
    description: str = ""


@dataclass(slots=True)
class BenchmarkCaseResult:
    """Evaluation result for an individual benchmark workload prompt."""

    case_id: str
    category: str
    prompt: str
    expected_layer: RouteLayer
    actual_layer: RouteLayer
    expected_intent: str
    actual_intent: str
    layer_match: bool
    intent_match: bool
    passed: bool
    latency_ms: float
    actual_cost_usd: float
    baseline_cost_usd: float
    failure_reason: str | None = None


@dataclass(slots=True)
class BenchmarkReport:
    """Aggregated accuracy, latency, and cost-savings report across workload cases."""

    run_id: str
    provider: ProviderType
    total_cases: int
    passed_cases: int
    accuracy_pct: float
    layer_distribution: dict[str, int] = field(default_factory=dict)
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    total_actual_cost_usd: float = 0.0
    total_baseline_cost_usd: float = 0.0
    total_saved_usd: float = 0.0
    cost_savings_pct: float = 0.0
    results: list[BenchmarkCaseResult] = field(default_factory=list)
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
