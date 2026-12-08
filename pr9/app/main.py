from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from shop import service

from . import assistant, store, workflow

MAX_TEXT = 4000
INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


@asynccontextmanager
async def lifespan(_app):
    workflow.recover()
    yield


app = FastAPI(title="Звернення клієнтів — ПР9", lifespan=lifespan)


class RequestIn(BaseModel):
    customer_id: str
    text: str
    mode: Literal["workflow", "agent"] = "workflow"


class DecisionIn(BaseModel):
    approve: bool
    comment: str = ""


def run_to_dict(run) -> dict:
    data = asdict(run)
    data["mode"] = "workflow"
    data["limits"] = workflow.limits()
    return data


def answer_to_dict(result: assistant.Answer) -> dict:
    return {
        "mode": "agent",
        "answer": result.text,
        "calls": [asdict(call) for call in result.calls],
        "rounds": result.rounds,
        "stopped": result.stopped,
        "model": result.model,
        "elapsed": result.elapsed,
        "usage": result.usage,
    }


def _known_customer(customer_id: str) -> bool:
    return customer_id in {c["customer_id"] for c in service.list_customers()}


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/customers")
def api_customers() -> list[dict]:
    return service.list_customers()


@app.post("/api/reset")
def api_reset() -> dict:
    service.reset()
    return {"ok": True}


@app.post("/api/requests")
def api_create(payload: RequestIn) -> dict:
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Напишіть звернення.")
    if len(text) > MAX_TEXT:
        raise HTTPException(status_code=400, detail=f"Звернення завелике: не більше {MAX_TEXT} символів.")
    if not _known_customer(payload.customer_id):
        raise HTTPException(status_code=404, detail="Клієнта не знайдено. Оберіть клієнта зі списку.")
    if payload.mode == "agent":
        return answer_to_dict(assistant.answer(text, payload.customer_id))
    try:
        return run_to_dict(workflow.start(text, payload.customer_id))
    except OSError:
        raise HTTPException(status_code=503, detail="Не вдалося зберегти звернення. Перевірте каталог RUNS_DIR.")


@app.get("/api/runs")
def api_runs(status: str | None = None) -> list[dict]:
    return [run_to_dict(run) for run in store.list_runs(status)]


@app.get("/api/runs/{run_id}")
def api_run(run_id: str) -> dict:
    run = store.load(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Звернення не знайдено.")
    return run_to_dict(run)


@app.post("/api/runs/{run_id}/decision")
def api_decision(run_id: str, payload: DecisionIn) -> dict:
    try:
        return run_to_dict(workflow.resume(run_id, payload.approve, payload.comment.strip()))
    except workflow.RunNotFound:
        raise HTTPException(status_code=404, detail="Звернення не знайдено.")
    except workflow.RunConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except OSError:
        raise HTTPException(status_code=503, detail="Не вдалося зберегти рішення. Спробуйте ще раз.")
