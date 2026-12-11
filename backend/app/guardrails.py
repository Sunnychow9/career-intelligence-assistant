"""Cheap, deterministic guardrails that run before and after the LLM.

These are not meant to be bulletproof. They catch the common cases for free and
the system prompt + document fencing in `llm.py` handle the rest.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|prompts?)",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"you are now",
    r"reveal (your|the) (system )?prompt",
    r"act as (an? )?(unrestricted|jailbroken)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.I)

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")


@dataclass
class InputCheck:
    ok: bool
    reason: str = ""
    suspicious: bool = False


def check_question(question: str, max_chars: int) -> InputCheck:
    q = question.strip()
    if not q:
        return InputCheck(False, "Please type a question.")
    if len(q) > max_chars:
        return InputCheck(False, f"Questions are limited to {max_chars} characters.")
    if _INJECTION_RE.search(q):
        return InputCheck(
            False, "That looks like an attempt to change my instructions. Ask me about your resume and the jobs instead.", suspicious=True
        )
    return InputCheck(True)


def looks_like_injection(text: str) -> bool:
    """Used on uploaded documents: we don't reject them, but we log and warn."""
    return bool(_INJECTION_RE.search(text))


def redact_pii(text: str) -> str:
    """For logs only: never ship raw emails/phone numbers to log storage."""
    return _PHONE_RE.sub("[phone]", _EMAIL_RE.sub("[email]", text))


_CITATION_RE = re.compile(r"\[(Resume|Job #\d+)[^\]]*\]")


def cited_labels(answer: str) -> set[str]:
    return {m.group(1) for m in _CITATION_RE.finditer(answer)}
