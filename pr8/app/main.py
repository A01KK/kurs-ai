from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from shop import service

from . import assistant, tools

app = FastAPI(title="Помічник клієнта — ПР8")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
MAX_QUESTION = 2000


class AskRequest(BaseModel):
    customer_id: str
    question: str


def answer_to_dict(result: assistant.Answer) -> dict:
    return {
        "answer": result.text,
        "calls": [asdict(call) for call in result.calls],
        "rounds": result.rounds,
        "stopped": result.stopped,
        "model": result.model,
        "elapsed": result.elapsed,
        "usage": result.usage,
    }


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/customers")
def api_customers() -> list[dict]:
    return service.list_customers()


@app.get("/api/tools")
def api_tools() -> list[dict]:
    return tools.specs()


@app.post("/api/reset")
def api_reset() -> dict:
    service.reset()
    return {"ok": True}


@app.post("/api/ask")
def api_ask(payload: AskRequest) -> dict:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Напишіть питання.")
    if len(question) > MAX_QUESTION:
        raise HTTPException(status_code=400,
                            detail=f"Питання завелике: не більше {MAX_QUESTION} символів.")
    known = {customer["customer_id"] for customer in service.list_customers()}
    if payload.customer_id not in known:
        raise HTTPException(status_code=404, detail="Клієнта не знайдено. Оберіть клієнта зі списку.")
    return answer_to_dict(assistant.answer(question, payload.customer_id))
