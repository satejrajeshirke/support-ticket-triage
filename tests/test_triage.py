import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from triage.model import TicketTriager, evaluate, load_test
from triage.synth import TEMPLATES, generate


@pytest.fixture(scope="module")
def triager():
    return TicketTriager().fit(generate())


def test_synthetic_data_balanced_and_deterministic():
    rows = generate(n_per_class=50, seed=1)
    assert len(rows) == 250 and rows == generate(n_per_class=50, seed=1)
    assert {r["category"] for r in rows} == set(TEMPLATES)
    assert all(r["priority"] == "low" for r in rows if r["category"] == "feedback")


@pytest.mark.parametrize("text,category", [
    ("I was charged twice for my subscription", "billing"),
    ("the app crashes every time I open settings", "technical"),
    ("my order ORD-12345 has not arrived", "shipping"),
    ("cannot log in, password reset mail missing", "account"),
    ("love the new dashboard design", "feedback"),
])
def test_clear_cases(triager, text, category):
    assert triager.triage(text).category == category


def test_urgency_rule_and_entities(triager):
    t = triager.triage("Production is down, API returns 502 for order #77881, contact ops@example.com")
    assert t.priority == "urgent" and t.team == "engineering-oncall"
    assert t.entities["order_id"] == ["#77881"] and t.entities["email"] == ["ops@example.com"]
    assert "502" in t.entities["error_code"]


def test_feedback_never_urgent(triager):
    assert triager.triage("URGENT: please add dark mode, love the product").priority == "low"


def test_low_confidence_goes_to_human(triager):
    t = TicketTriager(min_confidence=0.99).fit(generate(n_per_class=40)).triage("hmm something about stuff")
    assert t.route == "human_review" and "low confidence" in t.reasons[0]


def test_llm_fallback_decides_low_confidence():
    fake = type("F", (), {"with_structured_output": lambda self, schema: RunnableLambda(
        lambda prompt: schema(category="shipping"))})()
    t = TicketTriager(min_confidence=0.99, llm=fake).fit(generate(n_per_class=40)).triage("where is my parcel")
    assert t.category == "shipping" and t.route == "auto" and "LLM fallback" in t.reasons[-1]


def test_heldout_evaluation_numbers(triager):
    r = evaluate(triager, load_test())
    assert r["n"] == 30
    assert r["category_accuracy"] >= 0.7 and r["urgent_recall"] == 1.0
    assert r["auto_category_accuracy"] > r["category_accuracy"]  # confidence routing pays off


def test_api():
    from triage.api import app

    c = TestClient(app)
    assert c.post("/triage", json={"text": "refund my double payment"}).json()["team"] == "finance-support"
    body = c.post("/triage/batch", json={"tickets": [{"text": "site is down, urgent!"}, {"text": "nice app"}]}).json()
    assert body["urgent"] == 1 and len(body["results"]) == 2
