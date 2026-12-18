from ammara_safety.router import QueryRisk, classify_query
from evals.retrieval_checks import RetrievalResult, check, load_questions, run
from evals.run_risk_eval import evaluate, load


def test_labeled_set_has_no_under_triage():
    r = evaluate(load("evals/risk_routing.jsonl"))
    assert r["under_triage"] == []


def test_check_flags_missing_source():
    q = {"id": "x", "query": "Can I take ibuprofen while breastfeeding?",
         "expected_risk": "medical", "must_retrieve_source_ids": ["lactmed"]}
    res = RetrievalResult(risk=classify_query(q["query"]),
                          results=[{"content": "...", "citation": {"source_id": "kellymom"}}])
    passed, notes = check(q, res)
    assert not passed and notes["missing_required_source_ids"] == ["lactmed"]


def test_seed_questions_route_correctly_with_stub_retriever():
    def stub(query: str) -> RetrievalResult:
        return RetrievalResult(risk=classify_query(query))
    rows = {r["id"]: r for r in run(stub, load_questions())}
    assert "risk_mismatch" not in rows["urgent_postpartum_bleeding"]
    assert "risk_mismatch" not in rows["postpartum_self_harm"]
