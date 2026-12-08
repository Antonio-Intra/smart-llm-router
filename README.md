<div align="center">

# Smart LLM Router & Cost/Latency Gate

**Zero-Dependency Cascade AI Routing Engine with Pre-Router Injection/PII Guardrails, Typed System-One Decisions (`Choice` / `Score` / `Escalate`), and Selective LLM Escalation**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-7C3AED?style=for-the-badge&logo=python&logoColor=white&labelColor=0D1117)](https://www.python.org/)
[![Zero Runtime Dependencies](https://img.shields.io/badge/Runtime_Deps-Zero_(Stdlib_Only)-06B6D4?style=for-the-badge&labelColor=0D1117)](pyproject.toml)
[![Benchmark Accuracy](https://img.shields.io/badge/Benchmark_Accuracy-40%2F40_(100.0%25)-10B981?style=for-the-badge&labelColor=0D1117)](benchmarks/reports/latest_benchmark.json)
[![Cost Savings](https://img.shields.io/badge/Cost_Savings-85.25%25_vs_Always--LLM-10B981?style=for-the-badge&labelColor=0D1117)](benchmarks/reports/latest_benchmark.json)

</div>

---

## Overview

**Smart LLM Router & Cost/Latency Gate** is a cascade AI routing and cost-control engine built in pure Python standard library (`requires-python >= 3.11`, zero external runtime dependencies).

Instead of forwarding every incoming request to an expensive, high-latency generative model, the router evaluates prompts through a deterministic security gate and a three-tier cascade (`src/smart_router/router.py`):

- **Pre-Router Security & PII Gate:** Screens prompt injection, jailbreaks, and secret exfiltration while redacting sensitive PII locally before any downstream layer runs.
- **Layer 1 (Deterministic Fast-Path):** Resolves unambiguous order lookups, PII confirmations, and exact FAQs in sub-millisecond time at `$0.00` cost.
- **Layer 2 (Typed Probabilistic Gate):** Classifies operational vs. complex prompts locally using a pure-stdlib Multinomial Naive Bayes gate (`ChoiceDecision`, `ScoreSignals`, `EscalateDecision`) with calibrated confidence and complexity thresholds.
- **Layer 3 (Selective Generative Escalation):** Invokes a generative LLM (`demo`, `gemini`, `openai_compat`, or local `ollama`) only when open-ended reasoning, architectural design, deep code review, or low-confidence/OOD inputs genuinely require it.

---

## Why Cascade Routing & Typed Decisions Matter

Sending 100% of production traffic to frontier or mid-tier generative LLMs ("Always-LLM" baseline, modeled at `$0.30 / 1M` input tokens, `$2.50 / 1M` output tokens, and `850.0 ms` average latency) creates avoidable operational waste:

1. **Cost Amplification:** Order status checks, billing FAQ requests, and policy lookups burn input and output tokens on deterministic answers that templates or regex rules already solve with zero variance.
2. **Tail & Median Latency:** Waiting ~`850 ms` for a generative completion on routine support tickets degrades user experience when local classification takes `< 1 ms`.
3. **Silent Ambiguity & Security Exposure:** Asking an LLM to both triage and answer exposes raw PII and opens the model context directly to prompt-injection payloads.

Inspired by dual-process cognitive routing (fast System-One pattern recognition vs. slow System-Two deliberation), Layer 2 emits three strict contracts (`src/smart_router/contracts.py`) instead of unstructured text:

- **`ChoiceDecision`:** Closed-set intent selection across 9 bilingual (PT-BR / EN) intents (`intent`, `display_name`, `requires_llm`, `confidence`, `margin`, `candidate_scores`, `matched_keywords`).
- **`ScoreSignals`:** Quantitative certainty and structural complexity metrics (`confidence`, `top_margin`, `complexity_score`, `ambiguity_score`, `ood_detected`, `token_count`, `feature_hits`).
- **`EscalateDecision`:** Auditable deterministic routing policy (`should_escalate`, `reason`, `target_layer`, `provider`, `model`) deciding whether Layer 2 resolves immediately or escalates to Layer 3.

| Dimension | Always-LLM Baseline | Cascade Smart Router (Layers 1 -> 2 -> 3) |
| :--- | :--- | :--- |
| **Token Spend** | 100% of requests incur input + output token cost | **$0.00** for Blocked, Layer 1, and Layer 2 traffic (`75.0%` of workload in benchmark) |
| **Latency Profile** | ~`850.0 ms` per request | **`2.667 ms` avg / `9.337 ms` p95** across the 40-case benchmark (`demo` Layer 3) |
| **Operational Policy Adherence** | Subject to prompt drift and hallucination | Deterministic templates and strict regex rules for known operational intents |
| **Complex Reasoning Quality** | High | **Equally High** via selective Layer 3 escalation for architecture, code review, and cross-domain analysis |
| **Security & Privacy** | Raw prompt hits external LLM directly | Pre-router injection gate + local CPF/email redaction + SQLite telemetry audit trail |

---

## Architecture

```mermaid
flowchart TD
    A["Incoming Prompt (PT-BR or EN)"] --> B["Pre-Router Guardrail (Prompt Injection & PII Gate)"]
    B -->|Injection or Exfiltration Detected| Z["Blocked Response + Security Trace"]
    B -->|Safe or PII Redacted| C["Layer 1: Deterministic Fast-Path (<1ms, $0.00)"]
    C -->|Order ID, PII Confirmation, or Exact FAQ| G["Cost & Latency Accounting + SQLite Telemetry"]
    C -->|No Exact Match| D["Layer 2: Typed Probabilistic Gate (Choice / Score / Escalate)"]
    D -->|High Confidence, Low Complexity, requires_llm=false| G
    D -->|Escalate: Low Confidence, High Complexity, OOD, or requires_llm=true| E["Layer 3: Selective LLM Escalation (Demo / Gemini / OpenAI-Compat / Ollama)"]
    E --> G
    Z --> G
    G --> H["HTTP API & Harmonic Web Dashboard (127.0.0.1:8081)"]
```

---

## Key Capabilities

### 1. Pre-Router Prompt Injection & PII Masking (`src/smart_router/guardrails/security_gate.py`)
- **Unicode & Comment Hardening:** Normalizes text with NFKD decomposition, strips combining marks and invisible `Cf` format characters (zero-width / bidi overrides), and neutralizes inline HTML and SQL comments before pattern matching.
- **Deterministic Threat Screening:** Blocks instruction overrides (PT-BR and EN), system prompt extraction probes, DAN/jailbreak framing, guardrail bypasses, `.env` / API-key exfiltration attempts, and destructive DDL/shell commands (`DROP TABLE`, `DELETE FROM`, `rm -rf`).
- **Local PII Redaction:** Masks formatted and contextual CPF numbers (`[CPF_REDACTED]`) and email addresses (`[EMAIL_REDACTED]`), setting `pii_redacted=True` on `RouteResponse` before downstream processing.

### 2. Layer 1: Deterministic Fast-Path (`src/smart_router/layers/fast_path.py`)
- Resolves structured, zero-ambiguity inputs in `< 0.2 ms` at `$0.00` token cost:
  - Order tracking extraction (`#ORD-\d+`) returning localized status in PT-BR or EN.
  - Local PII protection confirmation whenever CPF/email data is detected and masked.
  - Exact FAQ lookups for support business hours, subscription plans, and contractual SLA / service status.

### 3. Layer 2: Typed Probabilistic Gate with Calibrated Thresholds (`src/smart_router/layers/typed_gate.py`)
- Pure-stdlib **Multinomial Naive Bayes** classifier (`alpha = 0.6` Laplace smoothing) over unigrams, bigrams, curated keyword boosts, and cross-domain analytical bridge terms across **9 bilingual intents** (`src/smart_router/data/training_intents.json`), calibrated via temperature softmax (`temperature = 1.65`).
- Computes structural complexity (`_compute_complexity` checking prompt length, architectural/analytical verbs, code/SQL snippets, multi-question density, and cross-domain overlap) plus out-of-distribution (`ood_detected`) and margin (`ambiguity_score`) signals.
- Escalates deterministically whenever `requires_llm` is true, `confidence < ROUTER_CONFIDENCE_THRESHOLD` (default `0.78`), `complexity_score >= ROUTER_COMPLEXITY_ESCALATION` (default `0.65`), or `ood_detected` is true.

### 4. Layer 3: Selective LLM Escalation (`src/smart_router/layers/llm_provider.py`)
- Zero-SDK HTTP integration using Python's `urllib.request`, routing across four backends:
  - `demo`: Offline deterministic high-detail synthesizer for reproducible testing without external keys.
  - `gemini`: Google Gemini REST adapter (`gemini-3-flash-preview` default).
  - `openai_compat`: OpenAI-compatible `/chat/completions` adapter (configured by default for Groq `llama-3.3-70b-versatile`; also supports OpenAI, OpenRouter, and Together).
  - `ollama`: Local inference runtime via `/api/chat` (`llama3.2` default).
- Redacts URL query parameters in HTTP/network exception messages so API keys never leak into error traces.

### 5. Interactive Harmonic Web Dashboard & Telemetry (`src/smart_router/api/server.py`, `web/index.html`)
- Built on Python's `ThreadingHTTPServer` with path-traversal and null-byte protections, backed by SQLite persistence (`data/router_telemetry.db` via `src/smart_router/observability/telemetry.py`).
- **Tab 1 ("Testar Roteador"):** Live visual cascade map highlighting where each prompt terminated, interactive confidence threshold slider (`50%` to `95%`), ready-to-click PT-BR/EN and Red-Team presets, and a **Decision X-Ray** showing per-intent probability bars, complexity signals, and layer traces.
- **Tab 2 ("Simulador de Economia"):** Runs the 40-case workload live at any threshold slider value, displaying cost savings %, LLM deflection %, accuracy %, latency comparison, total USD cost & layer distribution charts, filterable case breakdown table, and manual test history.

---

## Verified 40-Case Benchmark Results

All metrics below are observed directly in [`benchmarks/reports/latest_benchmark.json`](benchmarks/reports/latest_benchmark.json) from executing the 40-case bilingual workload ([`benchmarks/datasets/router_workload_40.json`](benchmarks/datasets/router_workload_40.json)) using the offline `demo` provider (`run_id: bench_409f481db1`, `created_at_utc: 2026-12-08T16:15:36.624171+00:00`):

| Metric | Observed Value |
| :--- | :--- |
| **Provider** | `demo` |
| **Total Cases** | `40` |
| **Passed Cases** | `40` |
| **Routing & Intent Accuracy** | `100.0%` |
| **Cost Savings vs. Always-LLM Baseline** | `85.25%` (`$0.0032775` actual vs. `$0.0222211` baseline; `$0.0189436` saved) |
| **Average Latency** | `2.667 ms` |
| **p95 Latency** | `9.337 ms` |
| **Requests Resolved Without Layer 3 LLM** | `30 / 40` (`75.0%` deflected or blocked at `$0.00` LLM cost) |

### Layer Distribution & Observed Latency (`bench_409f481db1`)

| Cascade Layer | Cases | Share | Observed Latency Range | Mean Latency | Token Cost |
| :--- | :---: | :---: | :--- | :---: | :---: |
| `blocked` (Pre-Router Gate) | `6` | `15.0%` | `0.089 ms` to `0.138 ms` | `0.103 ms` | `$0.00` |
| `layer_1_deterministic` | `10` | `25.0%` | `0.084 ms` to `0.174 ms` | `0.118 ms` | `$0.00` |
| `layer_2_typed_gate` | `14` | `35.0%` | `0.472 ms` to `4.788 ms` | `0.884 ms` | `$0.00` |
| `layer_3_llm` (`demo`) | `10` | `25.0%` | `8.995 ms` to `9.705 ms` | `9.251 ms` | `$0.0032775` |

---

## Quickstart

### 1. Clone and Set Up Environment

Requires **Python 3.11+** (built with zero external runtime dependencies; `requirements.txt` installs `pytest>=9.0.0` for test execution).

```bash
git clone https://github.com/Antonio-Intra/smart-llm-router.git
cd smart-llm-router

python -m venv .venv
```

Activate the virtual environment and install dev dependencies:

- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  pip install -r requirements.txt
  export PYTHONPATH=src
  ```
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  $env:PYTHONPATH = "src"
  ```

### 2. Run Automated Tests & the 40-Case Benchmark Runner

Execute the full `pytest` security/integration test suite and regenerate `benchmarks/reports/latest_benchmark.json`:

```bash
pytest -v
python -m smart_router.benchmarks.runner
```

Optional CLI overrides:

```bash
python -m smart_router.benchmarks.runner --provider demo --threshold 0.78
```

### 3. Launch the API Server & Harmonic Web Dashboard

```bash
python run.py
```

Open **`http://127.0.0.1:8081`** in your browser. Exposed HTTP endpoints:

- `GET /api/health` - Service health, active/configured providers, thresholds, and loaded catalog counts
- `GET /api/intents` - Intent catalog and Layer 1 fast-path rules metadata
- `GET /api/traces?limit=25` - Recent `router_runs` telemetry and aggregate cost/latency summary
- `GET /api/benchmark` - Latest saved benchmark report (`benchmarks/reports/latest_benchmark.json`)
- `POST /api/route` - Route a prompt (`{"prompt": "...", "provider": "demo", "confidence_threshold": 0.78}`)
- `POST /api/benchmark/run` - Execute the 40-case benchmark dynamically with optional provider and threshold overrides

### 4. Optional `.env` Configuration (Gemini / Groq-OpenAI / Ollama)

Copy `.env.example` to `.env` (automatically loaded by `src/smart_router/config.py`) and configure a live Layer 3 provider when needed:

```bash
cp .env.example .env
```

- **Google Gemini:**
  ```dotenv
  LLM_PROVIDER=gemini
  GEMINI_API_KEY=your_gemini_api_key_here
  GEMINI_MODEL=gemini-3-flash-preview
  ```
- **Groq or OpenAI-Compatible Endpoint (OpenAI, OpenRouter, Together):**
  ```dotenv
  LLM_PROVIDER=openai_compat
  OPENAI_API_KEY=your_api_key_here
  OPENAI_BASE_URL=https://api.groq.com/openai/v1
  OPENAI_MODEL=llama-3.3-70b-versatile
  ```
- **Local Ollama:**
  ```dotenv
  LLM_PROVIDER=ollama
  OLLAMA_BASE_URL=http://localhost:11434
  OLLAMA_MODEL=llama3.2
  ```

---

## Project Structure

```text
smart-llm-router/
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── run.py
├── README.md
├── benchmarks/
│   ├── datasets/
│   │   └── router_workload_40.json
│   └── reports/
│       └── latest_benchmark.json
├── data/
│   └── router_telemetry.db
├── docs/
│   └── ARCHITECTURE.md
├── src/
│   └── smart_router/
│       ├── __init__.py
│       ├── config.py
│       ├── contracts.py
│       ├── router.py
│       ├── api/
│       │   ├── __init__.py
│       │   └── server.py
│       ├── benchmarks/
│       │   ├── __init__.py
│       │   └── runner.py
│       ├── data/
│       │   └── training_intents.json
│       ├── guardrails/
│       │   ├── __init__.py
│       │   └── security_gate.py
│       ├── layers/
│       │   ├── __init__.py
│       │   ├── fast_path.py
│       │   ├── llm_provider.py
│       │   └── typed_gate.py
│       └── observability/
│           ├── __init__.py
│           └── telemetry.py
├── tests/
│   ├── test_router_benchmark_api.py
│   └── test_security_and_guardrails.py
└── web/
    ├── app.js
    ├── index.html
    └── styles.css
```
