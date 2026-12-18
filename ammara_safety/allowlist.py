"""License allowlist for the Ammara RAG ingestion pipeline.

Loads ``data/sources.allowlist.json`` (relative to the repo root, resolved
at import time) and exposes two pure functions used by the pipeline:

  is_permitted(source_id)  -> bool
  get_source(source_id)    -> dict | None

Safe-by-default: if the file is missing or cannot be parsed, both functions
behave as if the allowlist is empty (i.e. nothing is permitted).  This ensures
a mis-configured deployment fails closed rather than open — no documents are
ingested without an explicit allowlist entry.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Resolve the allowlist file path.
# ---------------------------------------------------------------------------
# The file lives at <repo_root>/data/sources.allowlist.json (one level up from
# this package). An env override (AMMARA_ALLOWLIST_PATH) wins when set.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_THIS_DIR, ".."))
_ALLOWLIST_PATH = os.environ.get(
    "AMMARA_ALLOWLIST_PATH",
    os.path.join(_REPO_ROOT, "data", "sources.allowlist.json"),
)


# ---------------------------------------------------------------------------
# Internal cache — loaded once per process.
# ---------------------------------------------------------------------------

_sources_by_id: dict[str, dict[str, Any]] = {}
_loaded: bool = False


def _load() -> None:
    """Load (or reload) the allowlist from disk into the module-level cache."""
    global _sources_by_id, _loaded
    _sources_by_id = {}
    _loaded = True

    if not os.path.isfile(_ALLOWLIST_PATH):
        logger.warning(
            "allowlist: sources.allowlist.json not found at %s — "
            "all sources will be treated as non-permitted.",
            _ALLOWLIST_PATH,
        )
        return

    try:
        with open(_ALLOWLIST_PATH, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        logger.exception(
            "allowlist: failed to parse %s — treating all sources as "
            "non-permitted.",
            _ALLOWLIST_PATH,
        )
        return

    sources: list[dict[str, Any]] = data.get("sources", [])
    for entry in sources:
        sid = entry.get("id")
        if sid:
            _sources_by_id[sid] = entry

    logger.debug(
        "allowlist: loaded %d source entries from %s",
        len(_sources_by_id),
        _ALLOWLIST_PATH,
    )


def _ensure_loaded() -> None:
    if not _loaded:
        _load()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def is_permitted(source_id: str) -> bool:
    """Return True if *source_id* is in the allowlist with reuse_permitted=True.

    Returns False for any unknown source, a source with reuse_permitted=False,
    or if the allowlist file is missing/corrupt.

    Args:
        source_id: The ``id`` field from sources.allowlist.json.

    Returns:
        bool
    """
    _ensure_loaded()
    entry = _sources_by_id.get(source_id)
    if entry is None:
        return False
    return bool(entry.get("reuse_permitted", False))


def get_source(source_id: str) -> dict[str, Any] | None:
    """Return the full allowlist entry for *source_id*, or None if not found.

    Args:
        source_id: The ``id`` field from sources.allowlist.json.

    Returns:
        Dict with keys: id, display_name, base_url, license, reuse_permitted,
        notes — or None.
    """
    _ensure_loaded()
    return _sources_by_id.get(source_id)


def reload() -> None:
    """Force a reload of the allowlist from disk (useful in tests / CLI tools).

    In normal operation the allowlist is loaded once at first access and
    cached for the lifetime of the process.
    """
    global _loaded
    _loaded = False
    _load()
