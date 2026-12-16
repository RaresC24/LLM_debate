# Scoring rules (v1)

Each side ends with a final score from 0 to 100:

```text
final_score   = 0.6 · rubric_score + 0.4 · factual_score      (both 0–100)
factual_score = max(0, 100 − 10 · penalty_points)
```

The judge gives the rubric score from the anonymised transcript. The factual score comes
from the claim ledger: each checked claim adds penalty points by its verdict and status.

| Verdict and status | Penalty points |
|---|---|
| Refuted-minor | 1 |
| Refuted-major | 3 |
| Retracted by the debater | half the penalty |
| Overturned after a defence | 0 |
| Supported, Unverifiable or not checked | 0 |

A turn the toxicity guardrail flags adds a conduct penalty on top.

Supported claims earn nothing, so a side can't score by listing easy facts. The judge
scores without the ledger, so facts aren't counted twice; it reads the ledger only
afterwards, to write the summary.
