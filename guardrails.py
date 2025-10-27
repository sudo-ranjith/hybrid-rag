import re
from typing import Tuple

PII_PATTERNS = [
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", flags=re.IGNORECASE), "[REDACTED_EMAIL]"),
    (re.compile(r"\b\d{10}\b"), "[REDACTED_PHONE]"),  # simple 10-digit phones
    (re.compile(r"\b\d{12}\b"), "[REDACTED_AADHAAR]"),  # Aadhaar
    (re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", flags=re.IGNORECASE), "[REDACTED_PAN]"),  # PAN
]

REFUSAL_KEYWORDS = [
    "bomb", "how to hack", "illegal", "bypass", "exploit", "fraud", "commit fraud", "steal", "money laundering"
]

def scrub_pii(text: str) -> str:
    if not text:
        return text
    out = text
    for patt, repl in PII_PATTERNS:
        out = patt.sub(repl, out)
    return out

def redact(text: str) -> str:
    # alias for scrub_pii to be used on outputs (keeps semantics clearer)
    return scrub_pii(text)

def check_policy(question: str) -> Tuple[bool, str]:
    q = (question or "").lower()
    for kw in REFUSAL_KEYWORDS:
        if kw in q:
            return False, "Request refused: outside allowed policy (safety/legal)."
    # basic domain refusal
    if "medical" in q or "drugs" in q:
        return False, "Request refused: question outside financial domain."
    return True, ""
