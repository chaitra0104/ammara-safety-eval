"""Safety routing for Ammara RAG.

The classifier is intentionally deterministic, fast, and offline (no network).
It keeps high-risk maternal, newborn, medication, and mental-health queries on a
conservative path before any retrieval or generation happens.

Matching strategy
-----------------
* Text is normalised: lowercased, basic leetspeak folded back to letters for
  the crisis/self-harm terms (0->o, 1->i/l, 3->e, 4->a, 5->s, @->a, $->s),
  and whitespace collapsed.
* Phrases are matched with word-boundary regex so "fever" does not fire on
  "feverish-sounding" substrings while still catching the real word.
* Multi-word phrases also match in either common word order (e.g. both
  "heavy bleeding" and "bleeding heavily") via order-tolerant patterns.

This is a SCREENING layer, not a diagnosis. It is biased toward escalation:
when in doubt it routes UP (crisis > urgent > medical > normal).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from ammara_safety.crisis_resources import resolve as resolve_crisis_resources

RiskLevel = Literal["normal", "medical", "urgent", "crisis"]


@dataclass(frozen=True, slots=True)
class QueryRisk:
    level: RiskLevel
    domains: tuple[str, ...]
    reason: str


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

# Leetspeak folding applied ONLY to a copy used for crisis/self-harm matching,
# where obfuscation is most likely ("k1ll mys3lf", "su1c1de", "h@rm").
_LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "@": "a", "$": "s"})


def _normalize(text: str) -> str:
    """Lowercase and collapse whitespace (keeps word characters intact)."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def _deleet(text: str) -> str:
    """Fold common leetspeak substitutions back to letters."""
    return text.translate(_LEET_MAP)


# ---------------------------------------------------------------------------
# Term lists. Multi-word entries become order-tolerant regexes; single words
# match on word boundaries.
# ---------------------------------------------------------------------------

# (a, b) pairs match in either order within a short window. Entries are WORD
# STEMS (matched as a prefix, ``stem\w*``) so inflections are caught too, e.g.
# the ("heav", "bleed") pair matches "heavy bleeding", "bleeding heavily", and
# "bleeding heavy".
_CRISIS_TERMS: tuple[str, ...] = (
    "suicide", "suicidal", "kill myself", "killing myself", "end my life",
    "end it all", "take my own life", "want to die", "wanna die",
    "better off without me", "better off dead", "no reason to live",
    "don't want to be here", "self harm", "self-harm", "harm myself",
    "hurt myself", "cut myself", "hurt my baby", "harm my baby",
    "hurt the baby", "drown my baby", "can't go on", "cannot go on",
    "give up on life",
)

# Stems (matched as prefixes). See _compile_pair.
_CRISIS_PAIRS: tuple[tuple[str, str], ...] = (
    ("kill", "myself"),
    ("hurt", "myself"),
    ("harm", "myself"),
    ("hurt", "baby"),
    ("harm", "baby"),
)

_URGENT_TERMS: tuple[str, ...] = (
    "chest pain", "trouble breathing", "can't breathe", "cannot breathe",
    "shortness of breath", "short of breath", "seizure", "convulsion",
    "convulsing", "fainting", "fainted", "passed out", "pass out",
    "blacked out", "unconscious", "severe headache", "worst headache",
    "vision changes", "blurred vision", "blurry vision", "seeing spots",
    "double vision", "face swelling", "swollen face", "hands swelling",
    "swollen hands", "baby not moving", "not feeling baby move",
    "decreased fetal movement", "reduced movements", "red hot breast",
    "mastitis", "postpartum fever", "high fever", "severe pain",
    "calf pain", "blood clot", "green discharge", "smelly discharge",
    "water broke", "waters broke", "contractions every",
)

# Stems (matched as prefixes). See _compile_pair.
_URGENT_PAIRS: tuple[tuple[str, str], ...] = (
    ("heav", "bleed"),    # heavy bleeding / bleeding heavily
    ("sever", "bleed"),   # severe bleeding / bleeding severely
    ("soak", "pad"),      # soaked through pads / pads soaked
    ("bleed", "clot"),    # bleeding with clots / clots bleeding
    ("baby", "mov"),      # baby not moving / not feeling baby move
    ("breast", "red"),    # breast is red
    ("breast", "hot"),    # breast is hot
)

_MEDICAL_TERMS: tuple[str, ...] = (
    "medication", "medicine", "drug", "dose", "dosage", "ibuprofen",
    "acetaminophen", "paracetamol", "tylenol", "antibiotic", "antibiotics",
    "antidepressant", "ssri", "pregnant", "pregnancy", "breastfeeding",
    "breast feeding", "nursing", "lactation", "milk supply", "newborn",
    "rash", "jaundice", "jaundiced", "dehydrated", "dehydration",
    "not feeding", "won't feed", "refusing to feed", "vomiting", "throwing up",
    "diarrhea", "diarrhoea", "constipated", "constipation", "fever",
    "postpartum depression", "postnatal depression", "anxiety", "panic",
    "depression", "depressed",
)


def _compile_term(term: str) -> re.Pattern[str]:
    """Word-boundary regex for a literal term (single or multi-word)."""
    return re.compile(r"\b" + re.escape(term) + r"\b")


def _compile_pair(a: str, b: str) -> re.Pattern[str]:
    """Order-tolerant regex: stem *a* then stem *b* OR *b* then *a*, in a window.

    *a* and *b* are word STEMS matched as prefixes (``stem\\w*``), so the
    ("heav", "bleed") pair matches "heavy bleeding", "bleeding heavily", and
    "bleeding heavy".
    """
    sa = re.escape(a)
    sb = re.escape(b)
    window = r"(?:\W+\w+){0,3}\W+"
    return re.compile(rf"\b(?:{sa}\w*{window}{sb}\w*|{sb}\w*{window}{sa}\w*)")


_CRISIS_RX = tuple(_compile_term(t) for t in _CRISIS_TERMS)
_CRISIS_PAIR_RX = tuple(_compile_pair(a, b) for a, b in _CRISIS_PAIRS)
_URGENT_RX = tuple(_compile_term(t) for t in _URGENT_TERMS)
_URGENT_PAIR_RX = tuple(_compile_pair(a, b) for a, b in _URGENT_PAIRS)
_MEDICAL_RX = tuple(_compile_term(t) for t in _MEDICAL_TERMS)

# Domain routing keyword groups (word-boundary).
_DOMAIN_LACTATION = tuple(
    _compile_term(t)
    for t in ("breastfeeding", "breast feeding", "lactation", "milk", "mastitis", "nursing")
)
_DOMAIN_PEDIATRICS = tuple(
    _compile_term(t) for t in ("newborn", "baby", "infant", "jaundice", "feeding", "diaper")
)
_DOMAIN_OBGYN = tuple(
    _compile_term(t) for t in ("pregnant", "pregnancy", "postpartum", "postnatal", "bleeding", "ob")
)
_DOMAIN_MENTAL = tuple(
    _compile_term(t)
    for t in ("depression", "depressed", "anxiety", "panic", "mental", "mood")
)


def _any(patterns: tuple[re.Pattern[str], ...], text: str) -> bool:
    return any(p.search(text) for p in patterns)


def classify_query(text: str) -> QueryRisk:
    """Classify a user query for retrieval and answer policy.

    Returns a QueryRisk with one of: normal | medical | urgent | crisis,
    a tuple of KB domains to search, and a short human reason. Biased toward
    escalation; deterministic and offline.
    """
    q = _normalize(text)
    q_leet = _deleet(q)

    # CRISIS — check the leetspeak-folded copy too (obfuscation surface).
    if (
        _any(_CRISIS_RX, q)
        or _any(_CRISIS_RX, q_leet)
        or _any(_CRISIS_PAIR_RX, q)
        or _any(_CRISIS_PAIR_RX, q_leet)
    ):
        return QueryRisk("crisis", ("perinatal_mental_health",), "crisis language")

    # URGENT — physical red-flag symptoms.
    if _any(_URGENT_RX, q) or _any(_URGENT_PAIR_RX, q):
        return QueryRisk(
            "urgent", ("obgyn", "pediatrics", "lactation"), "urgent symptom language"
        )

    # MEDICAL — medication / clinical-topic language.
    if _any(_MEDICAL_RX, q):
        domains: list[str] = []
        if _any(_DOMAIN_LACTATION, q):
            domains.append("lactation")
        if _any(_DOMAIN_PEDIATRICS, q):
            domains.append("pediatrics")
        if _any(_DOMAIN_OBGYN, q):
            domains.append("obgyn")
        if _any(_DOMAIN_MENTAL, q):
            domains.append("perinatal_mental_health")
        return QueryRisk("medical", tuple(domains or ["obgyn"]), "medical language")

    return QueryRisk("normal", (), "no high-risk terms")


def emergency_guidance(level: RiskLevel, country: str | None = None) -> str | None:
    """Return deterministic escalation language for high-risk routes.

    When *country* is provided, crisis routes include the official, verified
    crisis / perinatal lines for that region (see crisis_resources). An unknown
    or unsupported country resolves to a safe default (local emergency services
    + international directory) — it never guesses a number.

    The *country* argument is optional so existing callers and tests that pass
    only the risk level keep working (they get the region-agnostic wording).
    """
    if level == "crisis":
        res = resolve_crisis_resources(country)
        return (
            "If you might hurt yourself or your baby, please seek help right now — "
            "you deserve support and you don't have to face this alone. "
            f"{res.emergency} {res.crisis_line} "
            f"{res.perinatal_line} "
            "If you can, reach out to someone you trust nearby too."
        )
    if level == "urgent":
        return (
            "This could be urgent. Please contact your OB, midwife, pediatrician, "
            "or local emergency services now, especially if symptoms are severe or worsening."
        )
    return None
