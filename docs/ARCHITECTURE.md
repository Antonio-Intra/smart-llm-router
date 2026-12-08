# Smart LLM Router & Cost/Latency Gate Architecture

## 1. System Overview

The **Smart LLM Router & Cost/Latency Gate** is a zero-dependency, cascade AI routing engine built in Python 3.15. Instead of sending every incoming user prompt directly to an expensive, high-latency generative LLM ("Always-LLM" baseline), the router applies a three-tier filtering and decision funnel guarded by deterministic security checks and backed by SQLite telemetry.

```mermaid
flowchart TD
    A["Incoming Prompt (PT-BR or EN)"] --> B["Pre-Router Guardrail (Prompt Injection & PII Gate)"]
    B -->|Injection / Exfiltration Detected| Z["Blocked Response + Security Trace"]
    B -->|Safe / PII Redacted| C["Layer 1: Deterministic Fast-Path (<1ms, $0)"]
    C -->|Regex / Order ID / Exact FAQ Match| G["Cost & Latency Accounting + Telemetry SQLite DB"]
    C -->|No Deterministic Match| D["Layer 2: Typed Probabilistic Gate (Choice / Score / Escalate, ~2ms, $0)"]
    D -->|High Confidence & Low Complexity (requires_llm=false)| G
    D -->|Escalate (Low Confidence, High Complexity, or requires_llm=true)| E["Layer 3: Selective Generative LLM Escalation (Demo / Gemini / OpenAI-Compat / Ollama)"]
    E --> G
    Z --> G
```

---

## 2. Cascade Execution Model & System-One Typed Decisions

Inspired by dual-process cognitive routing (fast System-One pattern recognition vs. slow System-Two deliberative generation), the router separates **triage and structured classification** from **open-ended synthesis**:

### Pre-Router Guardrail (Security & Privacy Gate)
- **Prompt Injection Screening:** Scans incoming text deterministically for instruction-override signatures, system-prompt extraction probes, `.env` / API-key exfiltration attempts, and jailbreak framing before any classification or model cost occurs.
- **PII Masking:** Detects synthetic/real personal identifiers (CPF patterns, email addresses) and redacts them into safe tokens while recording `pii_redacted=True` on `RouteResponse`.

### Layer 1: Deterministic Fast-Path (`< 1 ms`, `$0.00`)
- Resolves structured, zero-ambiguity requests using compiled regular expressions and exact/normalized FAQ lookup tables:
  - Order code extraction (`#ORD-xxxx`) returning instant tracking/lookup responses.
  - PII detection and safe confirmation handling.
  - Exact policy/FAQ queries (support operating hours, subscription plan tiers, service status SLA).

### Layer 2: Typed Probabilistic Gate (`~2 ms`, `$0.00`)
Instead of asking a generative LLM "what does this user want?", Layer 2 computes a lightweight probabilistic classification entirely in stdlib Python (BM25/TF-IDF cosine scoring + keyword overlap + complexity heuristics) and emits three strictly typed contracts defined in `src/smart_router/contracts.py`:

1. **`ChoiceDecision`:** Selects a single closed-set intent from `training_intents.json` (`intent`, `display_name`, `requires_llm`, `confidence`, `margin` between top-1 and top-2 candidates, `candidate_scores`, `matched_keywords`).
2. **`ScoreSignals`:** Quantifies routing certainty and structural difficulty (`confidence`, `top_margin`, `complexity_score`, `ambiguity_score`, `ood_detected`, `token_count`, `feature_hits`).
3. **`EscalateDecision`:** Evaluates deterministic policy gates over the probabilistic signals (`should_escalate`, `reason`, `target_layer`, `provider`, `model`).

If `requires_llm` is `false`, confidence meets `confidence_threshold`, margin is healthy, and `complexity_score` stays below `complexity_escalation`, Layer 2 resolves the ticket immediately using the intent's verified operational template without calling any external API.

### Layer 3: Selective Generative LLM Escalation
Triggered **only** when `EscalateDecision.should_escalate` is `True` (open-ended architecture design, deep code review, multi-step analytical reasoning, or ambiguous/low-confidence prompts). Layer 3 routes through a uniform stdlib `urllib` adapter supporting:
- `demo`: Offline deterministic high-detail synthesis fallback (zero network dependency).
- `gemini`: Google Gemini REST API (`gemini-3-flash-preview` default).
- `openai_compat`: OpenAI-compatible chat completions endpoint (Groq, OpenAI, OpenRouter, Together).
- `ollama`: Local Ollama runtime (`http://localhost:11434`).

---

## 3. Threshold Calibration (`confidence_threshold` & `complexity_escalation`)

Two runtime thresholds govern the boundary between Layer 2 resolution and Layer 3 escalation:

| Parameter | Default | Effect When Raised | Effect When Lowered |
|---|---|---|---|
| `ROUTER_CONFIDENCE_THRESHOLD` | `0.78` | Higher Layer 2 precision; more borderline prompts escalate to Layer 3 (higher cost/latency). | More prompts stay in Layer 2 (lower cost/latency), with higher risk of misclassifying ambiguous intents. |
| `ROUTER_COMPLEXITY_ESCALATION` | `0.65` | Allows longer or multi-clause tickets to remain in Layer 2 if intent confidence is strong. | Escalates multi-question, code-heavy, or architectural prompts earlier even when keywords match a simple intent. |

In addition to single-score thresholding, `ScoreSignals.top_margin` guards against **confident ambiguity**: if two intents score nearly identically (small margin), `EscalateDecision` routes the query to Layer 3 instead of guessing.

---

## 4. Trade-Off Analysis: Cascade Router vs. Always-LLM Baseline

Every request records a `CostBreakdown` comparing actual cascade execution against an **Always-LLM Baseline** (assuming every non-blocked or total request calls a generative model priced at `LLM_INPUT_COST_PER_1M = $0.30` and `LLM_OUTPUT_COST_PER_1M = $2.50` with typical generative latency ~850 ms):

| Dimension | Always-LLM Baseline | Cascade Smart Router (Layers 1 -> 2 -> 3) |
|---|---|---|
| **Median Latency (p50)** | 700 ms to 1,500 ms per request | **< 3 ms** for Layer 1 & Layer 2 traffic (~60% of workload) |
| **API Token Spend** | 100% of queries incur input + output token cost | **$0.00** for Blocked, Layer 1, and Layer 2 queries |
| **Accuracy on Operational Intents** | High, but exposed to prompt drift & hallucinated policies | **Deterministic/Controlled** via verified templates & closed intents |
| **Accuracy on Complex Reasoning** | High | **Equally High** (selectively escalated to Layer 3) |
| **Security & Observability** | Single-layer prompt exposure | Pre-router injection gate + per-layer `LayerTrace` persisted in SQLite |

By reserving Layer 3 strictly for queries that demand open-ended reasoning, the architecture achieves substantial cost and p50 latency reductions while preserving generative quality where it genuinely matters.
