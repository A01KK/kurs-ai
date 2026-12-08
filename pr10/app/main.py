"""Веб-рівень застосунку: сторінка помічника оператора і JSON-ендпоінти.

Цей файл не знає ані який провайдер відповідає, ані скільки було спроб.
Тут вирішується: що приймаємо від сторінки, що віддаємо і з яким
HTTP-статусом, і як події фонової роботи стають потоком server-sent events.

Формат помилки — один для всього API:

    {"error": {"kind": "...", "message": "...", "retryable": false,
               "request_id": "...", "retry_after": 30}}

Статуси: 400 — некоректний запит або невідоме звернення; 404 — немає
такої чернетки; 409 — скасування вже завершеної; 429 — наш ліміт
(з `Retry-After`); 500 — лише неочікуваний баг, з номером запиту в журналі.
Збій провайдера сюди не доходить: він стається у фоні й приходить подією
`error` потоку.

Запуск із папки pr10:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

import json
import logging
import math
import traceback
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import gateway, jobs, limits, samples

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")

app = FastAPI(title="Помічник оператора — ПР10")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


class ApiError(Exception):
    def __init__(self, status: int, kind: str, message: str, *, retryable: bool = False,
                 retry_after: float | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.kind = kind
        self.message = message
        self.retryable = retryable
        self.retry_after = retry_after


class DraftIn(BaseModel):
    """Замовлення чернетки зі сторінки. `client` — ідентифікатор для
    обмеження частоти; у справжньому застосунку його взяв би веб-рівень
    із сесії."""

    request_id: str
    client: str = "anonymous"


def _error_response(status: int, kind: str, message: str, *, retryable: bool = False,
                    retry_after: float | None = None, request_id: str | None = None) -> JSONResponse:
    rid = request_id or uuid.uuid4().hex[:8]
    body: dict = {"kind": kind, "message": message, "retryable": retryable, "request_id": rid}
    headers: dict[str, str] = {}
    if retry_after is not None:
        body["retry_after"] = math.ceil(retry_after)
        headers["Retry-After"] = str(math.ceil(retry_after))
    return JSONResponse({"error": body}, status_code=status, headers=headers)


@app.exception_handler(ApiError)
async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
    return _error_response(exc.status, exc.kind, exc.message,
                           retryable=exc.retryable, retry_after=exc.retry_after)


@app.exception_handler(RequestValidationError)
async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
    return _error_response(400, "bad_request", "Некоректне тіло запиту.")


@app.exception_handler(StarletteHTTPException)
async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    kind = {404: "not_found", 405: "bad_request"}.get(exc.status_code, "bad_request")
    return _error_response(exc.status_code, kind, "Ресурс не знайдено." if exc.status_code == 404
                           else "Недопустимий метод або запит.")


@app.exception_handler(Exception)
async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
    rid = uuid.uuid4().hex[:8]
    log.error("запит %s: непередбачений збій\n%s", rid, traceback.format_exc())
    return _error_response(500, "internal",
                           "Внутрішня помилка. Повідомте номер запиту, щоб знайти її в журналі.",
                           request_id=rid)


def draft_to_dict(draft: jobs.Draft) -> dict:
    """Знімок чернетки для сторінки — без журналу подій (лише кількість)."""
    data = asdict(draft)
    data["events"] = len(draft.events)
    return data


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/health")
def api_health() -> dict:
    """Чинні налаштування — щоб сторінка показала, хто відповідає і які
    обмеження діють. Ключа тут немає."""
    return {"gateway": gateway.settings(), "limits": limits.settings()}


@app.get("/api/requests")
def api_requests() -> list[dict]:
    return [samples.public(s) for s in samples.all_samples()]


@app.post("/api/drafts", status_code=202)
def api_create(payload: DraftIn) -> dict:
    """Замовити чернетку. Повертає її стан одразу (202), далі сторінка
    слухає події. Збій провайдера сюди не доходить — він стається у фоні."""
    sample = samples.get(payload.request_id)
    if sample is None:
        raise ApiError(400, "bad_request", f"Немає звернення з номером «{payload.request_id}».")
    client = (payload.client or "anonymous")[:64]
    try:
        limits.acquire(client)
    except limits.RateLimited as exc:
        raise ApiError(429, "rate_limit",
                       f"Забагато замовлень за хвилину. Повторіть через {math.ceil(exc.retry_after)} с.",
                       retryable=True, retry_after=exc.retry_after)
    return draft_to_dict(jobs.start(sample, client))


@app.get("/api/drafts")
def api_drafts() -> list[dict]:
    return [draft_to_dict(d) for d in jobs.list_drafts()]


@app.get("/api/drafts/{draft_id}")
def api_draft(draft_id: str) -> dict:
    draft = jobs.get(draft_id)
    if draft is None:
        raise ApiError(404, "not_found", "Такої чернетки немає.")
    return draft_to_dict(draft)


@app.get("/api/drafts/{draft_id}/events")
def api_events(draft_id: str, request: Request) -> StreamingResponse:
    """Потік подій у форматі server-sent events. Браузер при обриві
    перепідключається сам і надсилає `Last-Event-ID` — звідси продовжуємо."""
    if jobs.get(draft_id) is None:
        raise ApiError(404, "not_found", "Такої чернетки немає.")
    try:
        since = int(request.headers.get("last-event-id") or 0)
    except ValueError:
        since = 0

    def stream() -> Iterator[str]:
        for event in jobs.subscribe(draft_id, since):
            if event is None:
                yield ": ping\n\n"
                continue
            data = json.dumps(event["data"], ensure_ascii=False)
            yield f"id: {event['id']}\nevent: {event['event']}\ndata: {data}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/drafts/{draft_id}/cancel")
def api_cancel(draft_id: str) -> dict:
    try:
        return draft_to_dict(jobs.cancel(draft_id))
    except jobs.NotFound:
        raise ApiError(404, "not_found", "Такої чернетки немає.")
    except jobs.Conflict as exc:
        raise ApiError(409, "conflict",
                       f"Чернетку вже завершено зі статусом «{exc.status}»: скасовувати нічого.")
