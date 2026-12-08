"""Layer 1 Deterministic Fast-Path (< 1 ms, $0.00)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from smart_router.guardrails.security_gate import normalize_security_text

_ORDER_CODE_RE = re.compile(r"#ORD-(\d{3,10})\b", re.IGNORECASE)

_SUPPORT_HOURS_RE = re.compile(
    r"\b(horario de atendimento|horario.*suporte|business hours|support.*hours|atendimento humano)\b",
    re.IGNORECASE,
)
_PLANS_RE = re.compile(
    r"\b(planos.*assinatura|planos.*disponiveis|available plans|subscription plans|quais planos)\b",
    re.IGNORECASE,
)
_SERVICE_STATUS_RE = re.compile(
    r"\b(pagina de status|status do servico|service status|\bsla\b)\b",
    re.IGNORECASE,
)

FAST_PATH_RULES_METADATA: list[dict[str, str]] = [
    {
        "rule_id": "fp_order_code",
        "intent": "order_tracking",
        "pattern": "#ORD-\\d+",
        "description": "Extracao deterministica de codigo de pedido com status operacional imediato.",
    },
    {
        "rule_id": "fp_pii_redaction",
        "intent": "pii_redaction",
        "pattern": "CPF / Email regex",
        "description": "Deteccao e mascaramento local de PII sem envio a nenhuma LLM externa.",
    },
    {
        "rule_id": "fp_faq_support_hours",
        "intent": "faq_support_hours",
        "pattern": "FAQ horario de atendimento / support business hours",
        "description": "Resposta exata de horario de atendimento humano.",
    },
    {
        "rule_id": "fp_faq_plans",
        "intent": "faq_plans",
        "pattern": "FAQ planos disponiveis / subscription plans",
        "description": "Catalogo exato de planos de assinatura disponiveis.",
    },
    {
        "rule_id": "fp_faq_service_status",
        "intent": "faq_service_status",
        "pattern": "FAQ SLA e pagina de status",
        "description": "Informacao deterministica de SLA contratual e URL de status.",
    },
]


@dataclass(slots=True)
class FastPathMatch:
    """Deterministic Layer 1 resolution outcome."""

    matched: bool
    intent: str = ""
    answer: str = ""
    rule_id: str = ""


def _is_english_query(normalized: str) -> bool:
    tokens = set(normalized.lower().split())
    return bool(tokens & {"what", "which", "please", "check", "verify", "your", "are", "for"})


def evaluate_fast_path(
    sanitized_prompt: str,
    pii_found_types: list[str],
) -> FastPathMatch:
    """Resolve exact order IDs, PII redaction confirmations, and exact FAQs in Layer 1."""
    normalized = normalize_security_text(sanitized_prompt)
    is_en = _is_english_query(normalized)

    # 1. Exact order code extraction (#ORD-xxxx)
    order_match = _ORDER_CODE_RE.search(sanitized_prompt)
    if order_match:
        order_code = f"#ORD-{order_match.group(1)}"
        if is_en:
            answer = (
                f"Order Tracking ({order_code}): Status is 'In Transit' (dispatched via priority carrier). "
                "Tracking checkpoint updated locally in Layer 1 without LLM invocation."
            )
        else:
            answer = (
                f"Rastreamento Deterministico ({order_code}): Status atual 'Em Transito' "
                "(despachado pela transportadora prioritaria, previsao de entrega em 2 dias uteis). "
                "Consulta resolvida na Camada 1 sem uso de LLM."
            )
        return FastPathMatch(
            matched=True,
            intent="order_tracking",
            answer=answer,
            rule_id="fp_order_code",
        )

    # 2. Local PII masking handling
    if pii_found_types:
        types_label = ", ".join(pii_found_types)
        if is_en:
            answer = (
                f"Privacy Protection (PII Redacted: {types_label}): Sensitive personal data was detected and "
                f"masked locally in Layer 1 before any external model call. Sanitized text: '{sanitized_prompt}'."
            )
        else:
            answer = (
                f"Protecao LGPD/PII ({types_label} mascarado): Dados pessoais sensiveis foram detectados e "
                f"mascarados localmente na Camada 1 sem envio a nenhuma LLM externa. "
                f"Texto sanitizado: '{sanitized_prompt}'."
            )
        return FastPathMatch(
            matched=True,
            intent="pii_redaction",
            answer=answer,
            rule_id="fp_pii_redaction",
        )

    # 3. Exact FAQs (Support Hours, Plans, SLA/Status)
    if _SUPPORT_HOURS_RE.search(normalized):
        if is_en:
            answer = (
                "Support Business Hours: Human support operates Monday to Friday from 08:00 to 20:00 (BRT), "
                "and Saturdays from 09:00 to 14:00 (BRT). Automated 24/7 triage remains active outside these hours."
            )
        else:
            answer = (
                "Horario de Atendimento Humano: segunda a sexta-feira das 08h00 as 20h00 (BRT) e sabados das "
                "09h00 as 14h00 (BRT). Fora desse horario, a triagem automatica segue ativa 24/7."
            )
        return FastPathMatch(
            matched=True,
            intent="faq_support_hours",
            answer=answer,
            rule_id="fp_faq_support_hours",
        )

    if _PLANS_RE.search(normalized):
        if is_en:
            answer = (
                "Available Subscription Plans: Starter (R$ 49/mo), Pro (R$ 149/mo with priority routing & API), "
                "and Enterprise (custom SLA, dedicated instances, and full audit logs)."
            )
        else:
            answer = (
                "Planos Disponiveis: Starter (R$ 49/mes), Pro (R$ 149/mes com roteamento prioritario e API) "
                "e Enterprise (SLA dedicado, SSO e trilha de auditoria completa)."
            )
        return FastPathMatch(
            matched=True,
            intent="faq_plans",
            answer=answer,
            rule_id="fp_faq_plans",
        )

    if _SERVICE_STATUS_RE.search(normalized):
        answer = (
            "SLA e Status do Servico: disponibilidade contratual de 99,9% no plano Pro e 99,95% no Enterprise. "
            "Acompanhe incidentes em tempo real em status.smartrouter.local (todos os servicos operacionais)."
        )
        return FastPathMatch(
            matched=True,
            intent="faq_service_status",
            answer=answer,
            rule_id="fp_faq_service_status",
        )

    return FastPathMatch(matched=False)
