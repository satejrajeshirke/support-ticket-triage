# Support Ticket Triage

![CI](https://github.com/satejrajeshirke/support-ticket-triage/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)

It automatically classifies incoming support tickets by **category** (billing, technical, account, shipping, feedback) and **priority**, extracts **order IDs, emails, error codes and amounts**, routes each ticket to the right team, and **sends low-confidence tickets to a human** (or, optionally, to an LLM) instead of guessing.

```
ticket ─► TF-IDF (word 1-2 grams + char 3-5 grams) ─► logistic regression ─► category + confidence
       ├► priority classifier + urgency rules ("production is down", "hacked", "asap") ─► priority
       ├► regex entities: order_id, email, error_code, amount
       └► confidence < 0.5 ? ─► human_review (or LLM fallback with a constrained label set) : auto ─► team queue
```

## Honest evaluation

The model is trained on **800 template-generated tickets** (`triage/synth.py`). It is tested on **30 hand-written tickets** (`data/test_tickets.jsonl`) with different wording: "my parcel", "debits on my statement", "the reset link has expired". This measures generalisation, not template memorisation.

`python -m triage.model`:

| Metric | Result |
|---|---|
| Category accuracy (all tickets) | **73.3%** (macro-F1 0.724) |
| Tickets handled automatically (confidence ≥ 0.5) | 56.7% |
| **Accuracy on automatically handled tickets** | **88.2%** |
| Urgent tickets caught (recall) | **3/3** |
| Priority accuracy | 73.3% |

The gap between 73% overall and 88% on automatic decisions is the point of confidence routing: the model handles the cases it is sure about, and people review the rest. Most errors are shipping tickets worded unlike the templates ("parcel", "box arrived crushed"). The fix is more varied training data or the LLM fallback, not tuning on the test set.

## Features

- Two classifiers sharing a word-plus-character n-gram representation, so misspellings and variants such as "pymt" or "log-in" still match.
- **Business rules on top of the model:** urgency keywords escalate a ticket to `urgent`, and feedback is never urgent. Every override is recorded in `reasons` for auditing.
- **LLM fallback** for low-confidence tickets (`LLM_MODEL=...`), constrained to the known labels through a dynamically built `Literal` schema, so the model cannot invent a category.
- Batch endpoint with counts of urgent tickets and tickets needing human review.

## Quick start

```bash
pip install -r requirements.txt
uvicorn triage.api:app --reload        # trains on startup in about 2 seconds
curl -X POST localhost:8000/triage -H "Content-Type: application/json" \
     -d '{"text": "Production is down! API returns 502 for order #77881"}'
# {"category": "technical", "priority": "urgent", "team": "engineering-oncall", "route": "auto",
#  "entities": {"order_id": ["#77881"], "error_code": ["502"]}, ...}
```

## Tests

`pytest -q` runs 12 tests: deterministic data, clear-case predictions, urgency and entity extraction, the feedback rule, human-review routing, LLM fallback with a fake model, the held-out evaluation figures (including that automatic decisions are more accurate than overall), and the API.

## License

MIT
