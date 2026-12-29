"""Tools the verification agent can call.

NLI models read language well but do arithmetic badly: "revenue grew 25%" against
"$100M in 2024" and "$110M in 2025" needs a calculation, not pattern matching. The
calculator tool parses percentage-change claims, pulls (year, value) facts out of the
evidence, computes the real change and compares.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..text import tokenize

_CHANGE = re.compile(
    r"\b(?P<verb>increase[sd]?|grew|grow[sn]?|rose|rise[sn]?|jump(?:ed|s)?|climb(?:ed|s)?|"
    r"decrease[sd]?|fell|fall[sn]?|drop(?:ped|s)?|declin(?:ed|es)|shr[ua]nk|"
    r"went (?:up|down))\b"
    r"(?P<mid>[^.%]{0,60}?)\bby\s+(?P<pct>\d+(?:\.\d+)?)\s*(?:%|percent)",
    re.IGNORECASE,
)
_DOWN = re.compile(r"decrease|fell|fall|drop|declin|shr|down", re.IGNORECASE)
_YEAR = re.compile(r"\b(19\d{2}|20\d{2})\b")
_AMOUNT = re.compile(
    r"(?<![\w.])\$?\s?(?P<num>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*"
    r"(?P<unit>trillion|billion|million|thousand|bn|m|k)?\b(?!\s*%)",
    re.IGNORECASE,
)
_SCALE = {
    "trillion": 1e12,
    "billion": 1e9,
    "bn": 1e9,
    "million": 1e6,
    "m": 1e6,
    "thousand": 1e3,
    "k": 1e3,
}
_VERB_WORDS = {
    "increase",
    "increased",
    "increases",
    "grew",
    "grows",
    "grown",
    "rose",
    "rises",
    "decrease",
    "decreased",
    "decreases",
    "fell",
    "falls",
    "dropped",
    "declined",
    "percent",
    "by",
    "went",
    "up",
    "down",
    "jumped",
    "climbed",
    "shrank",
}


@dataclass
class CalcResult:
    verdict: str  # SUPPORTED or CONTRADICTED
    claimed_pct: float
    actual_pct: float
    base: tuple[int, float]
    target: tuple[int, float]
    evidence: list[int]  # indices into the sentences passed in
    explanation: str


def parse_change_claim(claim: str) -> tuple[float, int | None, set[str]] | None:
    """Return (signed claimed % change, target year, metric keywords) or None."""
    m = _CHANGE.search(claim)
    if not m:
        return None
    pct = float(m.group("pct")) * (-1 if _DOWN.search(m.group("verb")) else 1)
    years = [int(y) for y in _YEAR.findall(claim)]
    keywords = {
        t
        for t in tokenize(claim)
        if not t.isdigit() and t not in _VERB_WORDS and not _YEAR.fullmatch(t) and len(t) > 2
    }
    return pct, (max(years) if years else None), keywords


def _amounts_by_year(sentence: str) -> list[tuple[int, float]]:
    """Pair each year in a sentence with the nearest following amount."""
    years = [(m.start(), int(m.group())) for m in _YEAR.finditer(sentence)]
    if not years:
        return []
    amounts = []
    for m in _AMOUNT.finditer(sentence):
        raw = m.group("num").replace(",", "")
        if _YEAR.fullmatch(raw):
            continue
        unit = (m.group("unit") or "").lower()
        amounts.append((m.start(), float(raw) * _SCALE.get(unit, 1.0)))
    out = []
    for pos, year in years:
        after = [a for a in amounts if a[0] > pos] or amounts
        if after:
            nearest = min(after, key=lambda a: abs(a[0] - pos))
            out.append((year, nearest[1]))
    return out


def calculator(claim: str, sentences: list[str], tolerance_pts: float = 1.0) -> CalcResult | None:
    """Check a percentage-change claim against year/value facts found in `sentences`."""
    parsed = parse_change_claim(claim)
    if parsed is None:
        return None
    claimed, target_year, keywords = parsed
    facts: dict[int, tuple[float, int]] = {}
    # Prefer facts from the sentences that share the most words with the claim (the right
    # entity and metric), so a distractor like "a rival's revenue was ..." loses.
    overlap = [len(keywords & set(tokenize(s))) for s in sentences]
    for i in sorted(range(len(sentences)), key=lambda i: -overlap[i]):
        s = sentences[i]
        if keywords and not overlap[i]:
            continue
        for year, value in _amounts_by_year(s):
            facts.setdefault(year, (value, i))
    if not facts:
        return None
    target_year = target_year if target_year in facts else max(facts)
    earlier = [y for y in facts if y < target_year]
    if not earlier:
        return None
    base_year = max(earlier)
    (v0, i0), (v1, i1) = facts[base_year], facts[target_year]
    if v0 == 0:
        return None
    actual = 100 * (v1 - v0) / v0
    ok = abs(actual - claimed) <= tolerance_pts
    expl = (
        f"({v1:,.0f} - {v0:,.0f}) / {v0:,.0f} = {actual:+.1f}% from {base_year} to "
        f"{target_year}; claim says {claimed:+.1f}%"
    )
    return CalcResult(
        "SUPPORTED" if ok else "CONTRADICTED",
        claimed,
        actual,
        (base_year, v0),
        (target_year, v1),
        sorted({i0, i1}),
        expl,
    )
