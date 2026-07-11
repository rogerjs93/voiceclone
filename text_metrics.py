"""Text comparison metrics (no heavy dependencies, so they're cheaply testable)."""
from __future__ import annotations

import re

_WORD_RE = re.compile(r"[a-z0-9']+")


def normalize_text(text: str) -> list[str]:
    """Lowercase, strip punctuation, split into word tokens."""
    return _WORD_RE.findall(text.lower())


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate via word-level Levenshtein distance, normalized by ref length."""
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cost = 0 if r == h else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1] / len(ref)
