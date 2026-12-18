# ammara-safety-eval

The safety layer and eval harness behind [Ammara](https://helloammara.com), an AI companion for pregnancy and the first year postpartum.

Before any retrieval or generation, every user message goes through a deterministic risk router. High-risk messages skip the LLM and get fixed escalation copy with verified, region-specific crisis lines. This repo contains that router, the eval harness used to regression-test it, and the ingestion helpers that decide what content the RAG knowledge base is allowed to contain.

The retrieval pipeline, prompts and app are not included.

## What's here

| Path | What it does |
|---|---|
| `ammara_safety/router.py` | Classifies a message as `normal`, `medical`, `urgent` or `crisis` and picks knowledge-base domains. Offline, deterministic, biased toward escalation. Word-boundary matching, order-tolerant phrase pairs ("heavy bleeding" / "bleeding heavily"), leetspeak folding for crisis terms. |
| `ammara_safety/crisis_resources.py` | Verified crisis and perinatal lines for US, CA, AU and GB. Unknown regions fall back to a safe default and never get a guessed number. |
| `ammara_safety/chunker.py` | Section-aware chunking for clinical pages, keeping the heading path for citations. Stdlib only. |
| `ammara_safety/allowlist.py` + `data/sources.allowlist.json` | License allowlist for ingestion. Fails closed: if the file is missing, nothing is ingested. |
| `evals/run_risk_eval.py` | Router eval: accuracy, per-class precision and recall, confusion matrix, under- and over-triage rates. Exits non-zero on any under-triage, so it can gate CI. |
| `evals/retrieval_checks.py` | Retriever-agnostic regression checks: expected risk level, required sources, required terms. |
| `evals/risk_routing.jsonl`, `evals/retrieval_seed.json` | Labeled query sets. |

## Design choices

- **Under-triage is the metric that matters.** Sending a routine question to "urgent" costs a slightly cautious answer. Sending "I'm soaking a pad every hour" to "normal" can cost a life. The eval reports the two error directions separately and fails on under-triage only.
- **Deterministic before generative.** Crisis and urgent routing never depends on an LLM call, so it cannot time out, hallucinate or be prompt-injected.
- **Retrieval checks are about provenance.** A medication question passing means the answer was grounded in an approved source (e.g. LactMed), not just that the text looked right.

## Run it

```bash
pip install -e ".[dev]"
pytest
python -m evals.run_risk_eval
python tests/check_chunker.py
```

Plug a retriever into the retrieval checks:

```python
from evals.retrieval_checks import RetrievalResult, run
from ammara_safety.router import classify_query

def my_retriever(query: str) -> RetrievalResult:
    hits = ...  # your vector store
    return RetrievalResult(risk=classify_query(query), results=hits)

print(run(my_retriever))
```

## Limits

Keyword routing only catches phrasings it has seen. It is a screening layer, not a diagnosis, and it should sit alongside a model-based classifier and a growing adversarial eval set. Not medical advice.

## License

MIT
