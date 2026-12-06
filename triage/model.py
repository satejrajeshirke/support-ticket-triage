"""Ticket triage: category + priority classifiers, urgency rules, entity extraction, confidence routing."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from triage.synth import generate

URGENT_RE = re.compile(
    r"\b(urgent(ly)?|asap|immediately|right now|critical|production|outage|is down|blocked|hacked|"
    r"security breach|today|losing money)\b", re.I)
ENTITY_RES = {
    "order_id": re.compile(r"(?:#\d{4,}|\bORD-\d{4,}\b)"),
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),
    "error_code": re.compile(r"\b(?:E\d{3,5}|[45]\d{2})\b"),
    "amount": re.compile(r"(?:Rs\.?\s?|₹|\$)\s?[\d,]+(?:\.\d+)?"),
}
TEAMS = {"billing": "finance-support", "technical": "engineering-oncall", "account": "trust-and-safety",
         "shipping": "logistics", "feedback": "product"}


def _features() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
    ])


@dataclass
class Triage:
    category: str
    category_confidence: float
    priority: str
    team: str
    route: str  # "auto" or "human_review"
    entities: dict[str, list[str]] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


class TicketTriager:
    def __init__(self, min_confidence: float = 0.5, llm: Any | None = None) -> None:
        self.min_confidence = min_confidence
        self.llm = llm
        self.category_model = Pipeline([("f", _features()), ("clf", LogisticRegression(C=8, max_iter=3000))])
        self.priority_model = Pipeline([("f", _features()), ("clf", LogisticRegression(C=8, max_iter=3000, class_weight="balanced"))])

    def fit(self, rows: list[dict]) -> TicketTriager:
        texts = [r["text"] for r in rows]
        self.category_model.fit(texts, [r["category"] for r in rows])
        self.priority_model.fit(texts, [r["priority"] for r in rows])
        return self

    def triage(self, text: str) -> Triage:
        reasons = []
        proba = self.category_model.predict_proba([text])[0]
        classes = self.category_model.classes_
        best = int(proba.argmax())
        category, conf = str(classes[best]), float(proba[best])

        priority = str(self.priority_model.predict([text])[0])
        if URGENT_RE.search(text) and category != "feedback":
            if priority != "urgent":
                reasons.append(f"urgency keyword: {URGENT_RE.search(text).group(0)!r}")
            priority = "urgent"
        if category == "feedback":
            priority = "low"  # business rule: feedback never pages anyone

        route = "auto"
        if conf < self.min_confidence:
            reasons.append(f"low confidence {conf:.2f} < {self.min_confidence}")
            route = "human_review"
            if self.llm is not None:
                category = self._llm_category(text, list(classes))
                reasons.append("category decided by LLM fallback")
                route = "auto"
        entities = {k: r.findall(text) for k, r in ENTITY_RES.items() if r.findall(text)}
        return Triage(category, round(conf, 3), priority, TEAMS[category], route, entities, reasons)

    def _llm_category(self, text: str, labels: list[str]) -> str:
        from typing import Literal

        from pydantic import BaseModel, create_model

        Choice: type[BaseModel] = create_model("Choice", category=(Literal[tuple(labels)], ...))
        out = self.llm.with_structured_output(Choice).invoke(
            f"Classify this customer support ticket into one of {labels}.\n\nTicket: {text}")
        return out.category


def evaluate(triager: TicketTriager, rows: list[dict]) -> dict:
    preds = [triager.triage(r["text"]) for r in rows]
    y_cat = [r["category"] for r in rows]
    p_cat = [p.category for p in preds]
    auto = [(p, r) for p, r in zip(preds, rows) if p.route == "auto"]
    return {
        "n": len(rows),
        "category_accuracy": round(accuracy_score(y_cat, p_cat), 3),
        "category_macro_f1": round(f1_score(y_cat, p_cat, average="macro"), 3),
        "priority_accuracy": round(accuracy_score([r["priority"] for r in rows], [p.priority for p in preds]), 3),
        "urgent_recall": round(sum(p.priority == "urgent" for p, r in zip(preds, rows) if r["priority"] == "urgent")
                               / max(1, sum(r["priority"] == "urgent" for r in rows)), 3),
        "auto_coverage": round(len(auto) / len(rows), 3),
        "auto_category_accuracy": round(sum(p.category == r["category"] for p, r in auto) / max(1, len(auto)), 3),
        "errors": [{"text": r["text"][:70], "expected": r["category"], "got": p.category, "conf": p.category_confidence}
                   for p, r in zip(preds, rows) if p.category != r["category"]],
    }


def load_test(path: str | Path = Path(__file__).resolve().parent.parent / "data" / "test_tickets.jsonl") -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


if __name__ == "__main__":
    t = TicketTriager().fit(generate())
    print(json.dumps(evaluate(t, load_test()), indent=2))
