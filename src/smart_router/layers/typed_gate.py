"""Layer 2 System-One Typed Gate: Multinomial Naive Bayes + Choice / Score / Escalate."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from smart_router.config import resolve_project_path
from smart_router.contracts import (
    ChoiceDecision,
    EscalateDecision,
    ProviderType,
    RouteLayer,
    RuntimeConfig,
    ScoreSignals,
)
from smart_router.guardrails.security_gate import normalize_security_text

_COMPLEXITY_VERBS_AND_TERMS = (
    "compare",
    "comparar",
    "arquitetura",
    "architecture",
    "trade-off",
    "tradeoff",
    "tradeoffs",
    "refatore",
    "refatorar",
    "refactor",
    "microservicos",
    "microservices",
    "design",
    "desenhar",
    "estrategia",
    "strategy",
    "reestruturamos",
    "reestruturar",
    "impacto cruzado",
    "causa raiz",
    "root cause",
    "race condition",
    "deadlock",
    "sharding",
    "saga",
    "sql",
    "join",
    "full table scan",
    "hipoteses",
    "cenarios",
    "scenarios",
    "decidir",
)

_OPERATIONAL_DOMAINS = (
    "order_tracking",
    "billing_invoice",
    "password_access",
    "bug_triage",
    "cancellation_refund",
    "shipping_eta",
)

_ANALYTICAL_BRIDGE_TERMS = frozenset(
    {
        "decidir",
        "reestruturamos",
        "reestruturar",
        "contratos",
        "fluxo",
        "impacto",
        "cruzado",
        "avaliando",
        "lucro",
        "margem",
        "ruptura",
        "suporte",
        "investigue",
        "hipoteses",
        "cenarios",
        "equilibrando",
        "equipe",
        "mudou",
        "cenario",
        "causa",
        "raiz",
        "correlacao",
        "tradeoff",
        "compare",
        "balancing",
        "payback",
        "churn",
    }
)


def _tokenize_with_ngrams(text: str) -> list[str]:
    norm = normalize_security_text(text).lower()
    unigrams = re.findall(r"[a-z0-9_]+", norm)
    tokens = list(unigrams)
    for idx in range(len(unigrams) - 1):
        tokens.append(f"{unigrams[idx]}_{unigrams[idx + 1]}")
    return tokens


class TypedGateClassifier:
    """Pure-stdlib Multinomial Naive Bayes classifier emitting Choice, Score, and Escalate contracts."""

    def __init__(self, training_intents_path: str | Path) -> None:
        self.intents_path = resolve_project_path(training_intents_path)
        raw = json.loads(self.intents_path.read_text(encoding="utf-8"))
        self.intents_catalog: list[dict[str, Any]] = list(raw.get("intents", []))
        self.intent_meta: dict[str, dict[str, Any]] = {
            str(item["intent"]): item for item in self.intents_catalog
        }

        self._vocab: set[str] = set()
        self._class_token_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._class_total_tokens: dict[str, int] = defaultdict(int)
        self._class_doc_counts: dict[str, int] = defaultdict(int)
        self._total_docs: int = 0
        self._normalized_keywords: dict[str, list[str]] = {}
        self._train()

    def _train(self) -> None:
        for item in self.intents_catalog:
            intent_name = str(item["intent"])
            keywords = [normalize_security_text(str(k)).lower() for k in item.get("keywords", [])]
            self._normalized_keywords[intent_name] = keywords

            phrases = list(item.get("training_phrases", []))
            for phrase in phrases:
                tokens = _tokenize_with_ngrams(str(phrase))
                self._class_doc_counts[intent_name] += 1
                self._total_docs += 1
                for tok in tokens:
                    self._vocab.add(tok)
                    self._class_token_counts[intent_name][tok] += 1
                    self._class_total_tokens[intent_name] += 1

            # Extra supervised weight for curated keywords in the intent catalog
            for kw in keywords:
                kw_tokens = _tokenize_with_ngrams(kw)
                self._class_doc_counts[intent_name] += 1
                self._total_docs += 1
                for tok in kw_tokens:
                    self._vocab.add(tok)
                    self._class_token_counts[intent_name][tok] += 3
                    self._class_total_tokens[intent_name] += 3

            # Boost analytical bridge terms on multi_step_analysis for cross-domain triage
            if intent_name == "multi_step_analysis":
                for bridge in _ANALYTICAL_BRIDGE_TERMS:
                    self._vocab.add(bridge)
                    self._class_token_counts[intent_name][bridge] += 4
                    self._class_total_tokens[intent_name] += 4

    def _compute_complexity(self, prompt: str, norm_lower: str, unigram_tokens: list[str]) -> tuple[float, list[str]]:
        score = 0.0
        hits: list[str] = []

        if len(unigram_tokens) >= 24:
            score += 0.25
            hits.append("long_prompt")
        elif len(unigram_tokens) >= 15:
            score += 0.14
            hits.append("medium_prompt")

        verb_hits = [term for term in _COMPLEXITY_VERBS_AND_TERMS if term in norm_lower]
        if verb_hits:
            score += min(0.55, 0.28 + 0.12 * (len(verb_hits) - 1))
            hits.extend(f"complex_term:{t}" for t in verb_hits[:4])

        if "```" in prompt or "`" in prompt or "def " in norm_lower or "select " in norm_lower:
            score += 0.35
            hits.append("code_or_sql_snippet")

        question_marks = prompt.count("?")
        if question_marks >= 2:
            score += 0.25
            hits.append("multiple_questions")

        # Cross-domain analytical tension (e.g., billing + architecture/strategy, shipping + margin + stockout)
        matched_op_domains = 0
        for op_intent in _OPERATIONAL_DOMAINS:
            kws = self._normalized_keywords.get(op_intent, [])
            if any(re.search(rf"\b{re.escape(kw)}\b", norm_lower) for kw in kws if kw):
                matched_op_domains += 1
        bridge_hits = [t for t in unigram_tokens if t in _ANALYTICAL_BRIDGE_TERMS]
        if matched_op_domains >= 2 or (matched_op_domains >= 1 and len(bridge_hits) >= 2):
            score += 0.45
            hits.append(f"cross_domain_analysis:{matched_op_domains}_domains")

        return round(min(1.0, score), 4), hits

    def classify(
        self,
        prompt: str,
        config: RuntimeConfig,
        confidence_threshold_override: float | None = None,
    ) -> tuple[ChoiceDecision, ScoreSignals, EscalateDecision]:
        """Classify prompt into a closed intent and evaluate escalation gates."""
        norm_lower = normalize_security_text(prompt).lower()
        unigram_tokens = re.findall(r"[a-z0-9_]+", norm_lower)
        all_tokens = _tokenize_with_ngrams(prompt)

        vocab_size = max(1, len(self._vocab))
        alpha = 0.6
        log_probs: dict[str, float] = {}
        matched_keywords_by_intent: dict[str, list[str]] = {}

        # 1. Multinomial Naive Bayes log-likelihood + keyword-hit boost
        for intent_name in self.intent_meta:
            prior = math.log(
                (self._class_doc_counts[intent_name] + 1.0)
                / (self._total_docs + len(self.intent_meta))
            )
            denom = self._class_total_tokens[intent_name] + alpha * vocab_size
            tok_counts = self._class_token_counts[intent_name]
            log_likelihood = 0.0
            for tok in all_tokens:
                if tok in self._vocab:
                    log_likelihood += math.log((tok_counts[tok] + alpha) / denom)

            kw_hits: list[str] = []
            for kw in self._normalized_keywords.get(intent_name, []):
                if kw and re.search(rf"\b{re.escape(kw)}\b", norm_lower):
                    kw_hits.append(kw)
            matched_keywords_by_intent[intent_name] = kw_hits

            kw_boost = min(4.8, 1.35 * len(kw_hits))
            log_probs[intent_name] = prior + log_likelihood + kw_boost

        # Bridge-term analytical boost so multi-domain strategic queries resolve to multi_step_analysis
        bridge_hits = [t for t in unigram_tokens if t in _ANALYTICAL_BRIDGE_TERMS]
        if "multi_step_analysis" in log_probs and len(bridge_hits) >= 2:
            log_probs["multi_step_analysis"] += min(6.0, 2.2 * len(bridge_hits))

        # 2. Temperature-calibrated softmax
        temperature = 1.65
        max_lp = max(log_probs.values())
        exp_scores = {
            name: math.exp((val - max_lp) / temperature)
            for name, val in log_probs.items()
        }
        total_exp = sum(exp_scores.values()) or 1.0
        probs = {
            name: round(val / total_exp, 4)
            for name, val in exp_scores.items()
        }

        ranked = sorted(probs.items(), key=lambda pair: pair[1], reverse=True)
        top_intent, top_prob = ranked[0]
        second_prob = ranked[1][1] if len(ranked) > 1 else 0.0
        top_margin = round(max(0.0, top_prob - second_prob), 4)

        top_meta = self.intent_meta[top_intent]
        requires_llm = bool(top_meta.get("requires_llm", False))
        top_kw_hits = matched_keywords_by_intent.get(top_intent, [])

        # 3. Complexity & OOD detection
        complexity_score, feature_hits = self._compute_complexity(prompt, norm_lower, unigram_tokens)
        vocab_overlap = sum(1 for tok in all_tokens if tok in self._vocab)
        ood_detected = (vocab_overlap == 0 and len(top_kw_hits) == 0) or (
            top_prob < 0.35 and len(top_kw_hits) == 0
        )
        ambiguity_score = round(max(0.0, min(1.0, 1.0 - top_margin)), 4)

        choice = ChoiceDecision(
            intent=top_intent,
            display_name=str(top_meta.get("display_name", top_intent)),
            requires_llm=requires_llm,
            confidence=top_prob,
            margin=top_margin,
            candidate_scores=dict(ranked),
            matched_keywords=top_kw_hits,
        )

        signals = ScoreSignals(
            confidence=top_prob,
            top_margin=top_margin,
            complexity_score=complexity_score,
            ambiguity_score=ambiguity_score,
            ood_detected=ood_detected,
            token_count=len(unigram_tokens),
            feature_hits=feature_hits,
        )

        # 4. Escalation policy gate
        conf_threshold = (
            confidence_threshold_override
            if confidence_threshold_override is not None
            else config.confidence_threshold
        )

        reasons: list[str] = []
        if choice.requires_llm:
            reasons.append(f"intent '{choice.intent}' has requires_llm=true")
        if choice.confidence < conf_threshold:
            reasons.append(
                f"confidence {choice.confidence:.2f} < threshold {conf_threshold:.2f}"
            )
        if signals.complexity_score >= config.complexity_escalation:
            reasons.append(
                f"complexity {signals.complexity_score:.2f} >= {config.complexity_escalation:.2f}"
            )
        if signals.ood_detected:
            reasons.append("out-of-distribution input detected")

        should_escalate = len(reasons) > 0
        target_layer = RouteLayer.LAYER_3_LLM if should_escalate else RouteLayer.LAYER_2_TYPED_GATE
        model_name = self._resolve_model_name(config)

        escalation = EscalateDecision(
            should_escalate=should_escalate,
            reason="; ".join(reasons) if reasons else "High-confidence operational intent resolved in Layer 2.",
            target_layer=target_layer,
            provider=config.provider,
            model=model_name if should_escalate else "",
        )

        return choice, signals, escalation

    def get_response_template(self, intent_name: str) -> str:
        meta = self.intent_meta.get(intent_name, {})
        return str(meta.get("response_template", "")).strip()

    @staticmethod
    def _resolve_model_name(config: RuntimeConfig) -> str:
        if config.provider == ProviderType.GEMINI:
            return config.gemini_model
        if config.provider == ProviderType.OPENAI_COMPAT:
            return config.openai_model
        if config.provider == ProviderType.OLLAMA:
            return config.ollama_model
        return "demo-cascade-synthesizer"
