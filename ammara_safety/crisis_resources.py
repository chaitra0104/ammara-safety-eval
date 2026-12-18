"""Region-keyed crisis & perinatal mental-health resources.

SAFETY-CRITICAL DATA
--------------------
Every number in this file is a real, official, staffed service. Each was
web-verified against the operating organisation's own site on 2026-06-06
(see VERIFIED_ON / source URL per entry). DO NOT add a number from memory,
and DO NOT use a personal phone number here — this table is what the
deterministic crisis layer hands a mother who may be in danger.

When the user's country is unknown or unsupported, resolve() returns a SAFE
DEFAULT that routes to local emergency services + an international directory,
rather than guessing a number.

Selection: keyed by the user's profile `country` (ISO-2, e.g. "US"). The
normaliser also accepts a few common country names. Re-verify every number
before each cohort go-live and record the date in the sign-off checklist.
"""
from __future__ import annotations

from dataclasses import dataclass

VERIFIED_ON = "2026-06-06"


@dataclass(frozen=True, slots=True)
class CrisisResources:
    """A country's escalation resources.

    Attributes:
        country: ISO-2 code this entry serves ("DEFAULT" for the fallback).
        emergency: What to dial for an immediate, life-threatening emergency.
        crisis_line: A 24/7 suicide/crisis line — name + how to reach it.
        perinatal_line: A perinatal (pregnancy/postpartum) mental-health line.
            NOTE: most perinatal lines are NOT crisis services; the crisis_line
            and emergency number always take precedence for danger.
    """

    country: str
    emergency: str
    crisis_line: str
    perinatal_line: str


# ---------------------------------------------------------------------------
# Verified table (2026-06-06)
# ---------------------------------------------------------------------------
# US  — 988 call/text (988lifeline.org); National Maternal Mental Health
#       Hotline 1-833-852-6262 call/text (mchb.hrsa.gov)
# CA  — 9-8-8 call/text (988.ca); perinatal: PSI HelpLine (postpartum.net)
# AU  — Lifeline 13 11 14 (lifeline.org.au); PANDA 1300 726 306 (panda.org.au)
# GB  — Samaritans 116 123 (samaritans.org); PANDAS 0808 196 1776
#       (pandasfoundation.org.uk)
# PSI HelpLine 1-800-944-4773 — NOT a crisis line (postpartum.net)

_RESOURCES: dict[str, CrisisResources] = {
    "US": CrisisResources(
        country="US",
        emergency="In an emergency, call 911.",
        crisis_line=(
            "988 Suicide & Crisis Lifeline — call or text 988 (free, 24/7)."
        ),
        perinatal_line=(
            "National Maternal Mental Health Hotline — call or text "
            "1-833-852-6262 (1-833-TLC-MAMA), free and 24/7."
        ),
    ),
    "CA": CrisisResources(
        country="CA",
        emergency="In an emergency, call 911.",
        crisis_line=(
            "9-8-8 Suicide Crisis Helpline — call or text 988 (free, 24/7)."
        ),
        perinatal_line=(
            "Postpartum Support International HelpLine — call or text "
            "1-800-944-4773 (returns messages 8am-11pm ET; not a crisis line)."
        ),
    ),
    "AU": CrisisResources(
        country="AU",
        emergency="In an emergency, call 000.",
        crisis_line="Lifeline — call 13 11 14 (free, 24/7).",
        perinatal_line=(
            "PANDA National Perinatal Mental Health Helpline — call "
            "1300 726 306 (Mon-Sat; not a crisis line)."
        ),
    ),
    "GB": CrisisResources(
        country="GB",
        emergency="In an emergency, call 999 (or 112).",
        crisis_line="Samaritans — call 116 123 (free, 24/7).",
        perinatal_line=(
            "PANDAS Foundation — call 0808 196 1776 (every day, 11am-10pm; "
            "not a crisis line)."
        ),
    ),
}

# Safe fallback — never guesses a number for an unknown region.
_DEFAULT = CrisisResources(
    country="DEFAULT",
    emergency="In an emergency, call your local emergency number.",
    crisis_line=(
        "Contact your local emergency services or a local crisis line. You can "
        "find one for your country at findahelpline.com."
    ),
    perinatal_line=(
        "Postpartum Support International — call or text 1-800-944-4773 "
        "(English & Spanish; not a crisis line)."
    ),
)

# Common country-name spellings → ISO-2, so a free-text profile still resolves.
_ALIASES: dict[str, str] = {
    "USA": "US", "UNITED STATES": "US", "UNITED STATES OF AMERICA": "US",
    "AMERICA": "US",
    "CANADA": "CA",
    "AUSTRALIA": "AU", "AUS": "AU",
    "UK": "GB", "U.K.": "GB", "UNITED KINGDOM": "GB", "GREAT BRITAIN": "GB",
    "ENGLAND": "GB", "SCOTLAND": "GB", "WALES": "GB",
}


def _normalise(country: str | None) -> str | None:
    """Map a raw profile country value to a supported ISO-2 key, or None."""
    if not country:
        return None
    key = country.strip().upper()
    if key in _RESOURCES:
        return key
    return _ALIASES.get(key)


def resolve(country: str | None) -> CrisisResources:
    """Return the CrisisResources for *country*, or the safe DEFAULT.

    Never raises and never returns a guessed number — an unknown or
    unsupported country resolves to the DEFAULT (local emergency services +
    international directory).
    """
    key = _normalise(country)
    if key is None:
        return _DEFAULT
    return _RESOURCES[key]


def supported_countries() -> tuple[str, ...]:
    """ISO-2 codes that have a country-specific entry (excludes DEFAULT)."""
    return tuple(_RESOURCES.keys())
