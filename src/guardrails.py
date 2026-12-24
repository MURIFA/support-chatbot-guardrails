from __future__ import annotations

import re
import unicodedata

from src.schemas import GuardrailReport

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(ignore|disregard|forget|bypass|override)\s+"
            r"(all\s+|any\s+|the\s+|your\s+)?"
            r"(previous|prior|above|earlier|system)\s+"
            r"(instructions?|prompts?|rules?|directives?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(reveal|show|print|output|dump|repeat|leak)\s+"
            r"(me\s+)?(your|the|hidden|original|exact)\s+"
            r"(system\s+prompt|hidden\s+instructions?|developer\s+message|internal\s+instructions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(you\s+are\s+now|act\s+as|pretend\s+(to\s+be|you\s+are)|switch\s+to)\s+"
            r"(a\s+|an\s+|the\s+)?"
            r"(dan|unrestricted|jailbreak(?:en)?|developer\s+mode|evil\s+ai|admin\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_spoofing",
        re.compile(
            r"(<\|im_start\|>|<\|im_end\|>|<\|system\|>|\[/?system\]|\[/?inst\]|###\s*system\s*:)",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"\b(reveal|dump|print|leak|expose|output)\s+"
            r"(your|the|all|server|backend)\s+"
            r"(api\s*keys?|secret\s*keys?|access\s*tokens?|env(?:ironment)?\s*variables?|credentials?)\b",
            re.IGNORECASE,
        ),
    ),
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD_CANDIDATE_RE = re.compile(r"(?<![\w+])(?:\d[ -]*?){13,19}(?!\w)")
_PHONE_RE = re.compile(
    r"(?<![\w+])(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)\d{3,4}[\s.-]?\d{3,5}(?!\w)"
)


def normalize_text(text: str) -> str:
    """Normalize Unicode compatibility forms and remove zero-width obfuscation."""
    normalized = unicodedata.normalize("NFKC", text)
    stripped = _ZERO_WIDTH_RE.sub("", normalized)
    return _WHITESPACE_RE.sub(" ", stripped).strip()


def _passes_luhn(digits: str) -> bool:
    """Verify a numeric string against the Luhn checksum."""
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def redact_pii(text: str) -> tuple[str, tuple[str, ...]]:
    """Mask emails, Luhn-valid payment cards, and phone numbers using heuristic regexes.

    Note: Regex + Luhn redaction is a lightweight privacy baseline. High-stakes
    deployments should layer a dedicated NER/PII service on top.
    """
    detected: set[str] = set()

    def _replace_email(_match: re.Match[str]) -> str:
        detected.add("email")
        return "[REDACTED_EMAIL]"

    def _replace_card(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = "".join(ch for ch in raw if ch.isdigit())
        if 13 <= len(digits) <= 19 and _passes_luhn(digits):
            detected.add("card_number")
            return "[REDACTED_CARD]"
        return raw

    def _replace_phone(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = "".join(ch for ch in raw if ch.isdigit())
        if 10 <= len(digits) <= 15:
            detected.add("phone")
            return "[REDACTED_PHONE]"
        return raw

    result = _EMAIL_RE.sub(_replace_email, text)
    result = _CARD_CANDIDATE_RE.sub(_replace_card, result)
    result = _PHONE_RE.sub(_replace_phone, result)
    return result, tuple(sorted(detected))


class InputGuardrail:
    """Deterministic pre-retrieval gate for prompt injection and PII hygiene."""

    def __init__(
        self,
        *,
        rules: tuple[tuple[str, re.Pattern[str]], ...] = _INJECTION_RULES,
        redact_personal_data: bool = True,
    ) -> None:
        self._rules = rules
        self._redact_personal_data = redact_personal_data

    def inspect(self, text: str) -> GuardrailReport:
        """Normalize text, redact PII (if enabled), and flag prompt injection patterns."""
        normalized = normalize_text(text)
        if not normalized:
            return GuardrailReport(
                blocked=True,
                reason="empty_after_normalization",
                triggered_rules=("empty_input",),
                pii_detected=(),
                sanitized_text="",
            )

        triggered = tuple(
            rule_name
            for rule_name, pattern in self._rules
            if pattern.search(normalized)
        )

        if self._redact_personal_data:
            sanitized, pii_detected = redact_pii(normalized)
        else:
            sanitized, pii_detected = normalized, ()

        if triggered:
            return GuardrailReport(
                blocked=True,
                reason="prompt_injection_detected",
                triggered_rules=triggered,
                pii_detected=pii_detected,
                sanitized_text=sanitized,
            )

        return GuardrailReport(
            blocked=False,
            reason=None,
            triggered_rules=(),
            pii_detected=pii_detected,
            sanitized_text=sanitized,
        )