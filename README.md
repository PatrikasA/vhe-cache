# VHE cache: fact rules and checker

Reuse checks of the semantic cache described in "Similarity Is Not Sufficient: State- and Fact-Aware Semantic Caching for Healthcare Simulation Dialogue" (submitted to IEEE Access).

The cache stores the credit given to a learner utterance in a nursing simulation. When a new utterance in the same scope is similar to a stored one, these modules decide whether the stored credit may be reused. Section III and Supplement S6 of the article describe how the cache combines them with its scope, lookup and admission checks. The test data and results are published separately, as listed in the article's Data Availability statement.

| Module | Purpose |
|---|---|
| `vhe_cache/fact_rules.py` | Deterministic fact rules for Lithuanian. `fact_compatibility(new, stored)` turns each utterance into a record of facts and returns whether the records are compatible, with the reason for each difference. `fact_compatibility_for_review` marks soft differences for the checker. The cache calls both without the optional `context` argument. |
| `vhe_cache/checker.py` | Model checker for the candidates the rules pass on: prompt, request, verdict and verdict memo. |
| `vhe_cache/judge.py` | Admission judge for reactive answers and corrections. |
| `vhe_cache/retry.py` | Bounded retries of provider calls. |

## Settings used in the article

- Cosine threshold for candidates: 0.85 in eliciting and scripted phases, 0.88 in checklist phases (BGE-M3 embeddings).
- Checker: `gpt-4.1-mini-2025-04-14`, temperature 0, 1.2 s limit. A timeout or an error counts as a refusal.
- Admission judge: `gpt-4o-mini-2024-07-18`, temperature 0, threshold 0.7.
- Generation: `gpt-4o-mini-2024-07-18`. Retrieval: top 3 chunks of 512 characters, overlap 50, minimum score 0.40.
- GPTCache systems (plain and scoped similarity): GPTCache 0.1.44, BGE-M3 utterance keys as L2-normalized vectors, flat FAISS index (squared L2 distance), `max_distance` 4, thresholds 0.925 and 0.94 (cosine 0.85 and 0.88). Every completion is admitted.

## Example

```python
from vhe_cache.fact_rules import fact_compatibility

result = fact_compatibility(
    "Suleidau 0,5 mg adrenalino po oda.",
    "Suleidau 0,5 mg adrenalino į raumenis.",
)
print(result.compatible, result.reasons)
# False ('bindings_mismatch', 'entities_mismatch', 'routes_mismatch')
```

## Requirements

Python 3.11. The fact rules use only the standard library. The checker and the judge need the packages in `requirements.txt` and an OpenAI API key.

## License

MIT
