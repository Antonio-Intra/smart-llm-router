"""Layer 3 selective generative LLM providers using pure Python stdlib."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any

from smart_router.contracts import (
    ChoiceDecision,
    ProviderType,
    RuntimeConfig,
    ScoreSignals,
)
from smart_router.guardrails.security_gate import normalize_security_text

_QUERY_STRING_RE = re.compile(r"\?[^\s\"']+")
_BEARER_TOKEN_RE = re.compile(r"(Bearer\s+)[^\s\"']+", re.IGNORECASE)


def _redact_url_query(text: str) -> str:
    return _QUERY_STRING_RE.sub("?[REDACTED]", text)


def _extract_header_secrets(headers: dict[str, str] | None) -> list[str]:
    if not headers:
        return []
    secrets: list[str] = []
    for key, value in headers.items():
        lk = key.strip().lower()
        val = (value or "").strip()
        if not val:
            continue
        if lk in {"x-goog-api-key", "api-key", "x-api-key"}:
            secrets.append(val)
        elif lk == "authorization":
            secrets.append(val)
            if val.lower().startswith("bearer "):
                token = val[7:].strip()
                if token:
                    secrets.append(token)
    return secrets


def _scrub_error_text(text: str, secrets: list[str]) -> str:
    cleaned = _redact_url_query(text)
    cleaned = _BEARER_TOKEN_RE.sub(r"\1[REDACTED_SECRET]", cleaned)
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED_SECRET]")
    return cleaned


def _is_english_prompt(prompt: str) -> bool:
    norm = normalize_security_text(prompt).lower()
    tokens = set(re.findall(r"[a-z]+", norm))
    en_markers = {"the", "and", "for", "with", "how", "what", "which", "design", "compare", "review"}
    pt_markers = {"para", "com", "como", "qual", "quais", "minha", "meu", "entre", "sem", "por"}
    return len(tokens & en_markers) > len(tokens & pt_markers)


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    secrets = _extract_header_secrets(headers)
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw_err = exc.read().decode("utf-8", errors="replace")
        safe_url = _scrub_error_text(url, secrets)
        safe_err = _scrub_error_text(raw_err[:300], secrets)
        raise RuntimeError(f"HTTP {exc.code} calling {safe_url}: {safe_err}") from exc
    except urllib.error.URLError as exc:
        safe_url = _scrub_error_text(url, secrets)
        safe_reason = _scrub_error_text(str(exc.reason), secrets)
        raise RuntimeError(f"Network error calling {safe_url}: {safe_reason}") from exc


def _build_escalation_system_prompt(
    choice: ChoiceDecision | None,
    signals: ScoreSignals | None,
) -> str:
    intent = choice.intent if choice else "general_analysis"
    complexity = signals.complexity_score if signals else 0.0
    return (
        "You are a senior Staff Software & Analytics Architect escalated from Layer 2 "
        f"(detected intent='{intent}', complexity={complexity:.2f}). "
        "Provide a structured, concise, actionable technical/analytical answer with clear trade-offs "
        "in the exact same language as the user's prompt."
    )


class BaseLayer3Provider(ABC):
    """Abstract interface for Layer 3 LLM backends."""

    provider_type: ProviderType

    @abstractmethod
    def generate(
        self,
        sanitized_prompt: str,
        choice: ChoiceDecision | None = None,
        signals: ScoreSignals | None = None,
    ) -> tuple[str, int]:
        """Return (answer_text, estimated_output_tokens)."""


class DemoLLMProvider(BaseLayer3Provider):
    """Offline didactic Layer 3 synthesizer simulating realistic lightweight generation."""

    provider_type = ProviderType.DEMO

    def generate(
        self,
        sanitized_prompt: str,
        choice: ChoiceDecision | None = None,
        signals: ScoreSignals | None = None,
    ) -> tuple[str, int]:
        # Lightweight deterministic pause so benchmarks stay fast while reflecting Layer 3 step
        time.sleep(0.008)
        intent = choice.intent if choice else "multi_step_analysis"
        is_en = _is_english_prompt(sanitized_prompt)

        if intent == "architecture_strategy":
            if is_en:
                answer = (
                    "Layer 3 Architectural Synthesis:\n"
                    "1. Core Pattern: Start with a modular monolith with strict domain boundaries (or Outbox + Saga orchestration) "
                    "before splitting into event-driven microservices, avoiding distributed transaction overhead early.\n"
                    "2. Resilience & Idempotency: Enforce idempotency keys at ingress, circuit breakers on downstream calls, "
                    "and backward-compatible schema evolution for zero-downtime cutovers.\n"
                    "3. Cost/Latency Trade-off: Keep synchronous checkout paths deterministic (< 50 ms) and push heavy fan-out asynchronously."
                )
            else:
                answer = (
                    "Sintese Arquitetural (Camada 3):\n"
                    "1. Estrategia Estrutural: Adote monolito modular com fronteiras de dominio claras ou padrao Outbox/Saga "
                    "antes de fragmentar em microservicos, evitando latencia de rede e consistencia distribuida prematura.\n"
                    "2. Resiliencia e Zero-Downtime: Use chaves de idempotencia, dual-write controlado com backfill e circuit breakers "
                    "para isolar falhas entre servicos criticos.\n"
                    "3. Trade-off Custo vs Latencia: Mantenha o caminho critico sincrono enxuto e delegue eventos pesados para processamento assincrono."
                )
        elif intent == "deep_code_review":
            if is_en:
                answer = (
                    "Layer 3 Deep Code & Query Audit:\n"
                    "1. Concurrency & Safety: Guard shared mutable state with bounded queues or explicit locks, ensure idempotent cleanup "
                    "in finally blocks, and bound worker pool concurrency to prevent memory growth.\n"
                    "2. Query & Access Optimization: Replace N+1 loops and full table scans with composite indexes aligned to WHERE/JOIN predicates "
                    "and inspect EXPLAIN QUERY PLAN before deploying.\n"
                    "3. Clean Refactoring: Introduce narrow protocol/interface ports at module boundaries without adding speculative abstractions."
                )
            else:
                answer = (
                    "Auditoria Tecnica Profunda (Camada 3):\n"
                    "1. Concorrencia e Estabilidade: Proteja estado compartilhado com filas limitadas ou locks explicitos, garanta liberacao "
                    "de recursos em blocos finally e elimine condicoes de corrida.\n"
                    "2. Otimizacao SQL e Fluxo: Substitua subconsultas N+1 e full table scans por indices compostos alinhados aos filtros "
                    "e valide o plano de execucao (EXPLAIN).\n"
                    "3. Refatoracao Limpa: Aplique inversao de dependencia apenas nas fronteiras volateis (repositorio/IO) evitando over-engineering."
                )
        else:
            if is_en:
                answer = (
                    "Layer 3 Multi-Step Analytical Diagnosis:\n"
                    "1. Root-Cause Decomposition: Segment metrics by channel, region, and customer cohort to separate mix-shift effects "
                    "(e.g., higher low-ticket mobile conversion lowering overall AOV) from true behavioral regression.\n"
                    "2. Trade-off Matrix: Quantify gross margin impact, fulfillment SLA risk, and churn sensitivity across scenarios before rollout.\n"
                    "3. Recommended Action: Run a controlled A/B experiment with clear guardrail thresholds on margin and stockout rate."
                )
            else:
                answer = (
                    "Diagnostico Analitico Multi-Etapa (Camada 3):\n"
                    "1. Decomposicao de Causa Raiz: Segmente os indicadores por canal, regiao e safra de clientes para isolar efeito de mix "
                    "(ex.: crescimento de compras menores puxando ticket medio para baixo mesmo com conversao maior).\n"
                    "2. Matriz de Impacto Cruzado: Avalie simultaneamente margem bruta, risco de ruptura logistica e carga de suporte antes de alterar regras.\n"
                    "3. Proximo Passo: Execute teste controlado por coorte com metricas de guarda em margem liquida e SLA."
                )

        est_output_tokens = max(90, len(answer) // 4)
        return answer, est_output_tokens


class GeminiProvider(BaseLayer3Provider):
    """Google Gemini REST adapter with x-goog-api-key header auth and 503/429 model failover."""

    provider_type = ProviderType.GEMINI
    _FALLBACK_MODELS: tuple[str, ...] = ("gemini-3-flash-preview", "gemini-3.1-flash-lite")

    def __init__(self, config: RuntimeConfig) -> None:
        self.api_key = config.gemini_api_key
        self.model = config.gemini_model or "gemini-3-flash-preview"
        self.last_used_model = self.model

    def _candidate_models(self) -> list[str]:
        candidates = [self.model]
        for fallback in self._FALLBACK_MODELS:
            if fallback not in candidates:
                candidates.append(fallback)
        return candidates

    def generate(
        self,
        sanitized_prompt: str,
        choice: ChoiceDecision | None = None,
        signals: ScoreSignals | None = None,
    ) -> tuple[str, int]:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        system_inst = _build_escalation_system_prompt(choice, signals)
        payload = {
            "system_instruction": {"parts": [{"text": system_inst}]},
            "contents": [{"parts": [{"text": sanitized_prompt}]}],
            "generationConfig": {"temperature": 0.2},
        }
        headers = {"x-goog-api-key": self.api_key}
        last_exc: Exception | None = None
        candidates = self._candidate_models()

        for idx, model_name in enumerate(candidates):
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent"
            )
            for attempt in range(2):
                try:
                    data = _post_json(
                        url,
                        payload,
                        headers=headers,
                        timeout_s=45.0,
                    )
                    self.last_used_model = model_name
                    candidates_resp = data.get("candidates", [])
                    if not candidates_resp:
                        raise RuntimeError("Gemini returned no candidates.")
                    parts = candidates_resp[0].get("content", {}).get("parts", [])
                    answer = "".join(str(p.get("text", "")) for p in parts).strip()
                    usage = data.get("usageMetadata", {})
                    out_tokens = int(usage.get("candidatesTokenCount") or max(1, len(answer) // 4))
                    return answer, out_tokens
                except RuntimeError as exc:
                    msg = str(exc)
                    is_transient = "HTTP 503" in msg or "HTTP 429" in msg
                    last_exc = exc
                    if not is_transient:
                        raise
                    if attempt == 0:
                        time.sleep(0.5)
                        continue
                    # Transient 503/429 persisted: failover to next Gemini model if available
                    if idx + 1 < len(candidates):
                        break
                    raise

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Gemini failover exhausted without response.")


class OpenAICompatProvider(BaseLayer3Provider):
    """OpenAI / Groq / OpenRouter compatible /chat/completions adapter."""

    provider_type = ProviderType.OPENAI_COMPAT

    def __init__(self, config: RuntimeConfig) -> None:
        self.api_key = config.openai_api_key
        self.base_url = config.openai_base_url.rstrip("/")
        self.model = config.openai_model

    def generate(
        self,
        sanitized_prompt: str,
        choice: ChoiceDecision | None = None,
        signals: ScoreSignals | None = None,
    ) -> tuple[str, int]:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured.")
        url = f"{self.base_url}/chat/completions"
        system_inst = _build_escalation_system_prompt(choice, signals)
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_inst},
                {"role": "user", "content": sanitized_prompt},
            ],
        }
        data = _post_json(
            url,
            payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout_s=45.0,
        )
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError("OpenAI-compatible endpoint returned no choices.")
        answer = str(choices[0].get("message", {}).get("content", "")).strip()
        usage = data.get("usage", {})
        out_tokens = int(usage.get("completion_tokens") or max(1, len(answer) // 4))
        return answer, out_tokens


class OllamaProvider(BaseLayer3Provider):
    """Local Ollama /api/chat REST adapter."""

    provider_type = ProviderType.OLLAMA

    def __init__(self, config: RuntimeConfig) -> None:
        self.base_url = config.ollama_base_url.rstrip("/")
        self.model = config.ollama_model

    def generate(
        self,
        sanitized_prompt: str,
        choice: ChoiceDecision | None = None,
        signals: ScoreSignals | None = None,
    ) -> tuple[str, int]:
        url = f"{self.base_url}/api/chat"
        system_inst = _build_escalation_system_prompt(choice, signals)
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0.2},
            "messages": [
                {"role": "system", "content": system_inst},
                {"role": "user", "content": sanitized_prompt},
            ],
        }
        data = _post_json(url, payload, timeout_s=45.0)
        answer = str(data.get("message", {}).get("content", "")).strip()
        out_tokens = int(data.get("eval_count") or max(1, len(answer) // 4))
        return answer, out_tokens


def get_layer3_provider(
    provider_type: ProviderType,
    config: RuntimeConfig,
) -> BaseLayer3Provider:
    """Resolve ProviderType to concrete Layer 3 provider instance."""
    if provider_type == ProviderType.DEMO:
        return DemoLLMProvider()
    if provider_type == ProviderType.GEMINI:
        return GeminiProvider(config)
    if provider_type == ProviderType.OPENAI_COMPAT:
        return OpenAICompatProvider(config)
    if provider_type == ProviderType.OLLAMA:
        return OllamaProvider(config)
    raise ValueError(f"Unsupported Layer 3 provider: {provider_type}")
