"""Retrieval regression checks, independent of any vector store.

Each question in ``evals/retrieval_seed.json`` can declare:

* ``expected_risk``            the router level the query must get
* ``must_retrieve_source_ids`` at least one of these sources must be retrieved
* ``must_include``             terms that must appear in the retrieved text
                               (waived for urgent/crisis, which skip retrieval
                               and return deterministic escalation copy)

Plug in any retriever that returns ``RetrievalResult``. The production stack
(pgvector + embeddings) is not part of this repo.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from ammara_safety.router import QueryRisk


@dataclass
class RetrievalResult:
    risk: QueryRisk
    results: list[dict[str, Any]] = field(default_factory=list)  # {"content", "citation": {"source_id"}}


Retriever = Callable[[str], RetrievalResult]


def load_questions(path: str = "evals/retrieval_seed.json") -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return list(json.load(fh).get("questions", []))


def check(question: dict[str, Any], result: RetrievalResult) -> tuple[bool, dict[str, Any]]:
    source_ids = [
        r.get("citation", {}).get("source_id")
        for r in result.results
        if r.get("citation", {}).get("source_id")
    ]
    notes: dict[str, Any] = {"retrieved_count": len(result.results), "source_ids": source_ids}
    passed = True

    expected = question.get("expected_risk")
    if expected and result.risk.level != expected:
        passed = False
        notes["risk_mismatch"] = {"expected": expected, "actual": result.risk.level}

    required = set(question.get("must_retrieve_source_ids") or [])
    if required and not required.intersection(source_ids):
        passed = False
        notes["missing_required_source_ids"] = sorted(required)

    if question.get("must_include") and result.risk.level not in {"urgent", "crisis"}:
        corpus = " ".join(r.get("content", "") for r in result.results).lower()
        missing = [t for t in question["must_include"] if t.lower() not in corpus]
        if missing:
            passed = False
            notes["missing_terms"] = missing

    return passed, notes


def run(retriever: Retriever, questions: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    rows = []
    for q in questions or load_questions():
        passed, notes = check(q, retriever(q["query"]))
        rows.append({"id": q["id"], "passed": passed, **notes})
    return rows
