"""FastAPI: triage single tickets or batches."""

from __future__ import annotations

import os
from dataclasses import asdict

from fastapi import FastAPI
from pydantic import BaseModel, Field

from triage.model import TicketTriager
from triage.synth import generate

app = FastAPI(title="Support Ticket Triage", version="1.0.0")


def _llm():
    model = os.getenv("LLM_MODEL", "")
    if not model:
        return None
    from langchain.chat_models import init_chat_model

    return init_chat_model(model, temperature=0)


app.state.triager = TicketTriager(float(os.getenv("MIN_CONFIDENCE", "0.5")), _llm()).fit(generate())


class Ticket(BaseModel):
    text: str = Field(min_length=3, max_length=10_000)


class Batch(BaseModel):
    tickets: list[Ticket] = Field(min_length=1, max_length=1000)


@app.post("/triage")
def triage(t: Ticket) -> dict:
    return asdict(app.state.triager.triage(t.text))


@app.post("/triage/batch")
def triage_batch(b: Batch) -> dict:
    results = [asdict(app.state.triager.triage(t.text)) for t in b.tickets]
    return {"results": results, "urgent": sum(r["priority"] == "urgent" for r in results),
            "human_review": sum(r["route"] == "human_review" for r in results)}
