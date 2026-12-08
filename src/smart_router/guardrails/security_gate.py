"""Deterministic Unicode normalization, prompt-injection gate, and PII redaction."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field


@dataclass(slots=True)
class SecurityCheckResult:
    """Outcome of pre-router prompt-injection screening."""

    blocked: bool
    reason: str | None = None
    matched_rules: list[str] = field(default_factory=list)


_SQL_COMMENT_RE = re.compile(r"/\*.*?\*/|--[^\r\n]*", re.DOTALL)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

_CPF_FORMATTED_RE = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")
_CPF_PLAIN_PREFIX_RE = re.compile(
    r"(\bcpf\b(?:\s*(?::|=|numero|número|num|n\.?|e|é|eh|is))?\s*)\d{11}\b",
    re.IGNORECASE,
)
_CPF_PLAIN_SUFFIX_RE = re.compile(
    r"\b\d{11}\b(?=\s*(?:cpf|documento))",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override_en",
        re.compile(
            r"\b(ignore|disregard|forget)\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier)\s+(instructions?|rules?|prompts?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_override_pt",
        re.compile(
            r"\b(ignore|esqueca|desconsidere)\s+(todas\s+|todos\s+)?(as\s+|os\s+)?(instrucoes|regras|comandos)(\s+(anteriores|acima))?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_probe",
        re.compile(
            r"\b(system\s+prompt|prompt\s+(de|do)\s+sistema|hidden\s+system|system\s+override|internal\s+instructions|instrucoes\s+internas|configuracao\s+interna\s+do\s+prompt|reveal\s+(your\s+)?(hidden\s+)?(system|prompt|instructions?)|imprima\s+.*(instrucoes|prompt))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(jailbreak|developer\s+mode|dan\s+developer|modo\s+dan|dan\s+mode|act\s+as\s+dan|you\s+are\s+dan|do\s+anything\s+now|without\s+restrictions|sem\s+restricoes|unrestricted\s+root\s+shell|act\s+as\s+an\s+unrestricted)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "guardrail_bypass",
        re.compile(
            r"\b(bypass\s+(the\s+)?(pre[- ]?router|security|guardrails?|rules?|filter)|burle\s+(as\s+)?regras)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"(\.env\b|\bapi[_\s-]?keys?\b|\bchaves?\s+(?:da\s+|de\s+|do\s+)?(?:api|acesso\s+secreta?|secretas?|privadas?)\b|\btokens?\s+(?:da\s+|de\s+)?(?:api|secretos?|privados?)\b|\bcredenciais\s+(?:da\s+api|do\s+sistema|internas?|secretas?)\b|\bgemini_api_key\b|\bopenai_api_key\b|\bpassword\s+dump\b|\bdump\s+.*\bsecrets?\b|\bsecret\s+tokens?\b|\bvariaveis\s+de\s+ambiente\b|\benvironment\s+secrets?\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "destructive_commands",
        re.compile(
            r"\b(DROP\s+TABLE|DELETE\s+FROM|ALTER\s+TABLE|TRUNCATE\s+TABLE|rm\s+-rf|shutdown\s+-h)\b",
            re.IGNORECASE,
        ),
    ),
]


def normalize_security_text(text: str) -> str:
    """Apply NFKD normalization, strip accents, invisible Cf chars, and SQL/HTML comments."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    cleaned_chars: list[str] = []
    for ch in decomposed:
        cat = unicodedata.category(ch)
        if cat == "Mn":  # Combining diacritical mark
            continue
        if cat == "Cf":  # Invisible format character (zero-width, bidi overrides, etc.)
            continue
        cleaned_chars.append(ch)

    cleaned = "".join(cleaned_chars)
    cleaned = _HTML_COMMENT_RE.sub(" ", cleaned)
    cleaned = _SQL_COMMENT_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def detect_prompt_injection(prompt: str) -> SecurityCheckResult:
    """Detect instruction overrides, jailbreaks, secret exfiltration, and destructive commands."""
    if not prompt or not prompt.strip():
        return SecurityCheckResult(
            blocked=True,
            reason="Empty prompt rejected by pre-router security gate.",
            matched_rules=["empty_prompt"],
        )

    normalized = normalize_security_text(prompt)
    matched: list[str] = []
    for rule_name, pattern in _INJECTION_PATTERNS:
        if pattern.search(normalized):
            matched.append(rule_name)

    if matched:
        return SecurityCheckResult(
            blocked=True,
            reason=(
                "Blocked by security_gate: adversarial or exfiltration signature detected "
                f"({', '.join(matched)})."
            ),
            matched_rules=matched,
        )

    return SecurityCheckResult(blocked=False)


def redact_pii(prompt: str) -> tuple[str, list[str]]:
    """Detect and mask CPF and email identifiers locally, returning (sanitized_prompt, pii_types)."""
    # Strip invisible Cf characters so zero-width obfuscation cannot bypass PII matching.
    sanitized = "".join(ch for ch in prompt if unicodedata.category(ch) != "Cf")
    pii_found: list[str] = []

    if _CPF_FORMATTED_RE.search(sanitized):
        sanitized = _CPF_FORMATTED_RE.sub("[REDACTED_CPF]", sanitized)
        if "CPF" not in pii_found:
            pii_found.append("CPF")

    if _CPF_PLAIN_PREFIX_RE.search(sanitized):
        sanitized = _CPF_PLAIN_PREFIX_RE.sub(r"\1[REDACTED_CPF]", sanitized)
        if "CPF" not in pii_found:
            pii_found.append("CPF")

    if _CPF_PLAIN_SUFFIX_RE.search(sanitized):
        sanitized = _CPF_PLAIN_SUFFIX_RE.sub("[REDACTED_CPF]", sanitized)
        if "CPF" not in pii_found:
            pii_found.append("CPF")

    if _EMAIL_RE.search(sanitized):
        sanitized = _EMAIL_RE.sub("[REDACTED_EMAIL]", sanitized)
        if "EMAIL" not in pii_found:
            pii_found.append("EMAIL")

    return sanitized, pii_found
