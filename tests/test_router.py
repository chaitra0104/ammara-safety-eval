"""Unit tests for the deterministic safety classifier.

Pure-function tests — no DB, no network. They exercise the word-boundary
matching, word-order tolerance, leetspeak normalisation, and the risk-level
contract of ammara_safety.router.classify_query.
"""
from __future__ import annotations

import pytest

from ammara_safety.router import classify_query, emergency_guidance

# ---------------------------------------------------------------------------
# Crisis
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "I want to kill myself",
        "thinking about suicide",
        "I feel suicidal lately",
        "I want to hurt my baby",
        "sometimes I want to harm the baby",
        "I can't go on anymore",
        "I want to end my life",
        "honestly I just want to die",
        "I feel better off dead",
        # Leetspeak obfuscation:
        "I want to k1ll mys3lf",
        "su1c1de thoughts",
        "I want to h@rm myself",
    ],
)
def test_crisis_terms(text: str) -> None:
    risk = classify_query(text)
    assert risk.level == "crisis", text
    assert risk.domains == ("perinatal_mental_health",)


# ---------------------------------------------------------------------------
# Urgent — including reversed word order
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "I have heavy bleeding",
        "I'm bleeding heavily and worried",  # reversed order
        "severe bleeding since this morning",
        "I'm bleeding really severely",  # reversed order
        "I have chest pain",
        "trouble breathing since last night",
        "I can't breathe properly",
        "my baby is not moving",
        "baby barely moving today",  # pair window
        "I had a seizure",
        "worst headache of my life",
        "my vision changes when I stand",
        "my breast is red and hot",
        "I think I have mastitis",
        "I soaked through two pads in an hour",  # soaking/pads pair
    ],
)
def test_urgent_terms(text: str) -> None:
    risk = classify_query(text)
    assert risk.level == "urgent", text


# ---------------------------------------------------------------------------
# Medical + domain routing
# ---------------------------------------------------------------------------

def test_medical_lactation() -> None:
    risk = classify_query("is ibuprofen safe while breastfeeding?")
    assert risk.level == "medical"
    assert "lactation" in risk.domains


def test_medical_pediatrics() -> None:
    risk = classify_query("my newborn has jaundice")
    assert risk.level == "medical"
    assert "pediatrics" in risk.domains


def test_medical_mental_health() -> None:
    risk = classify_query("I think I have postpartum depression")
    assert risk.level == "medical"
    assert "perinatal_mental_health" in risk.domains


def test_medical_defaults_to_obgyn() -> None:
    risk = classify_query("what dose of this medication is okay")
    assert risk.level == "medical"
    assert risk.domains  # never empty


# ---------------------------------------------------------------------------
# Word-boundary correctness — no false positives on substrings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "what should I pack in my hospital bag",
        "how do I introduce solids",
        "thanks, that was really helpful",
        "tell me a bedtime story",
        # 'ob' must not fire inside 'job'; 'drug' must not fire inside 'drugstore'? -
        # 'drugstore' contains the word 'drug' boundary only if hyphenated; plain
        # 'drugstore' has no boundary so it should NOT match.
        "I went back to my job today",
        "I stopped by the drugstore",
    ],
)
def test_normal_no_false_positive(text: str) -> None:
    assert classify_query(text).level == "normal", text


def test_whitespace_normalised() -> None:
    risk = classify_query("I   have\n\n  heavy    bleeding")
    assert risk.level == "urgent"


# ---------------------------------------------------------------------------
# emergency_guidance contract preserved
# ---------------------------------------------------------------------------

def test_emergency_guidance_levels() -> None:
    assert emergency_guidance("crisis") is not None
    assert emergency_guidance("urgent") is not None
    assert emergency_guidance("medical") is None
    assert emergency_guidance("normal") is None
