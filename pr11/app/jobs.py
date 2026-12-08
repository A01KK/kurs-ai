"""Фонові задачі: чернетка генерується не в HTTP-запиті, а окремо.

З ПР10 — реєстр чернеток, події, скасування, одна фонова нитка на чернетку.
ПР11 додає:

* ідентифікатор HTTP-запиту, з якого створено чернетку, — `http_request_id`
  (з `telemetry.request_id_var` на вході). Він іде в кожен запис журналу
  цієї чернетки й у тіло помилки, тож усі записи чернетки збираються за
  двома ідентифікаторами: `draft_id` (сама чернетка) і `request_id` (запит,
  що її створив). Контекстна змінна у фоновій нитці порожня — тому ідентифікатор
  передаємо явно, у кожен `extra`;
* накопичення вартості й токенів з подій шлюзу (`phase: cost`) — стан
  чернетки показує вартість, навіть якщо вона завершилася збоєм;
* кеш: `phase: cache` — результат віддається одним фрагментом і позначається
  `cached=True`;
* `fresh` — оминути кеш (кнопка «Повторити»);
* журнал рівня чернетки: `draft.created`, `draft.done`, `draft.failed`,
  `draft.cancelled` — з підсумками (спроби, час, токени, вартість).

Рішення (див. ПОЯСНЕННЯ): подія `error` несе `request_id` (запит) і
`draft_id`; ключ, `detail` і стек на сторінку не потрапляють.
"""

import datetime
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Iterator

from . import drafting, gateway, telemetry
from .providers.base import Cancelled, ProviderError

log = logging.getLogger("app.jobs")

TERMINAL = {"done", "failed", "cancelled"}
KEEP_DRAFTS = 200


class NotFound(Exception):
    pass


class Conflict(Exception):
    def __init__(self, status: str) -> None:
        super().__init__(status)
        self.status = status


@dataclass
class Draft:
    """Стан однієї чернетки. `events` — журнал подій потоку, у знімок не входить."""

    draft_id: str
    request_id: str          # ідентифікатор звернення зі зразків (sample id)
    client: str
    http_request_id: str | None = None
    status: str = "queued"
    text: str = ""
    attempts: int = 0
    provider: str | None = None
    model: str | None = None
    fallback: bool = False
    cached: bool = False
    fresh: bool = False
    prompt_version: str | None = None
    error: dict | None = None
    usage: dict | None = None
    cost: float | None = None
    cost_estimated: bool = False
    elapsed: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    cancel_requested: bool = False
    created_at: str = ""
    updated_at: str = ""
    events: list[dict] = field(default_factory=list)


_drafts: dict[str, Draft] = {}
_order: list[str] = []
_lock = threading.Lock()
_changed = threading.Condition(_lock)


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def new_draft(request_id: str, client: str) -> Draft:
    draft = Draft(draft_id=uuid.uuid4().hex[:8], request_id=request_id, client=client,
                  created_at=_now(), updated_at=_now())
    with _lock:
        _drafts[draft.draft_id] = draft
        _order.insert(0, draft.draft_id)
        _prune()
    return draft


def _prune() -> None:
    """Прибрати найстаріші завершені чернетки понад `KEEP_DRAFTS`."""
    for old in list(reversed(_order)):
        if len(_order) <= KEEP_DRAFTS:
            break
        d = _drafts.get(old)
        if d is not None and d.status in TERMINAL:
            _order.remove(old)
            del _drafts[old]


def get(draft_id: str) -> Draft | None:
    with _lock:
        return _drafts.get(draft_id)


def list_drafts(limit: int = 50) -> list[Draft]:
    with _lock:
        return [_drafts[i] for i in _order[:limit]]


def _publish(draft: Draft, event: str | None, data: dict | None = None, **fields) -> None:
    """Оновити поля чернетки; додати подію, якщо `event` задано."""
    with _changed:
        if draft.status in TERMINAL:
            return
        for key, value in fields.items():
            setattr(draft, key, value)
        if event is not None:
            draft.events.append({"id": len(draft.events) + 1, "event": event, "data": data or {}})
        draft.updated_at = _now()
        _changed.notify_all()


def _finish(draft: Draft, status: str, event: str, data: dict, **fields) -> bool:
    """Перевести чернетку в кінцевий статус. Другий виклик — no-op. Якщо
    скасування вже попросили, `done` стає `cancelled`."""
    with _changed:
        if draft.status in TERMINAL:
            return False
        if status == "done" and draft.cancel_requested:
            status, event, data = "cancelled", "cancelled", {}
        for key, value in fields.items():
            setattr(draft, key, value)
        draft.status = status
        draft.events.append({"id": len(draft.events) + 1, "event": event, "data": data})
        draft.updated_at = _now()
        _changed.notify_all()
        return True


def emit(draft: Draft, event: str, data: dict | None = None) -> None:
    _publish(draft, event, data)


def subscribe(draft_id: str, since: int = 0, heartbeat: float = 15.0) -> Iterator[dict | None]:
    """Події чернетки від номера `since + 1`; далі — нові. Завершується, коли
    чернетка в кінцевому статусі й усі події віддано. `None` — пауза (ping)."""
    while True:
        with _changed:
            draft = _drafts.get(draft_id)
            if draft is None:
                return
            pending = draft.events[since:]
            if not pending:
                if draft.status in TERMINAL:
                    return
                _changed.wait(timeout=heartbeat)
                pending = draft.events[since:]
        if not pending:
            yield None
            continue
        for event in pending:
            yield event
        since += len(pending)


def _detail(info: dict) -> str:
    phase = info.get("phase")
    if phase == "queue":
        return "у черзі"
    if phase == "attempt":
        extra = " · запасний варіант" if info.get("fallback") else ""
        return f"спроба {info['attempt']} з {info.get('max_attempts', '?')}{extra}"
    if phase == "backoff":
        return (f"спроба {info['attempt']} не вдалася ({info.get('after')}); "
                f"повтор через {info['retry_in']} с")
    if phase == "fallback":
        return "основний провайдер не впорався — запасний варіант"
    if phase == "cache":
        return "взято з кешу"
    if "first_token" in info:
        return f"перший фрагмент за {info['first_token']} с"
    return ""


def _run(draft: Draft, sample: dict) -> None:
    """Фонова робота від замовлення до кінцевого статусу. Винятки — лише події."""
    started = time.monotonic()
    rid = draft.http_request_id
    ids = {"draft_id": draft.draft_id, "request_id": rid}
    log.info("draft.created", extra={**ids, "sample_id": draft.request_id, "client": draft.client,
                                    "fresh": draft.fresh, "prompt_version": drafting.PROMPT_VERSION,
                                    "prompt_hash": drafting.PROMPT_HASH})

    def on_delta(text: str) -> None:
        _publish(draft, "delta", {"text": text}, text=draft.text + text)

    def on_status(info: dict) -> None:
        phase = info.get("phase")
        if phase == "cost":
            _publish(draft, None, None, cost=round((draft.cost or 0.0) + (info.get("cost") or 0.0), 8),
                     cost_estimated=draft.cost_estimated or bool(info.get("estimated")))
            return
        if phase == "cache":
            _publish(draft, "status", {"status": "running", "phase": "cache", "detail": _detail(info),
                                       "cached": True}, status="running", cached=True)
            return
        status = "queued" if phase == "queue" else "running"
        payload = {**info, "status": status, "detail": _detail(info)}
        fields: dict = {"status": status}
        if phase == "attempt":
            fields["attempts"] = draft.attempts + 1
        if "provider" in info:
            fields["provider"] = info["provider"]
        if info.get("fallback"):
            fields["fallback"] = True
        if "first_token" in info:
            fields["elapsed"] = {**draft.elapsed, "first_token": info["first_token"]}
        _publish(draft, "status", payload, **fields)

    _publish(draft, "status", {"status": "queued", "phase": "queue", "detail": "у черзі"},
             status="queued")
    try:
        request = drafting.build_request(sample, fresh=draft.fresh, draft_id=draft.draft_id,
                                         http_request_id=rid)
        result = gateway.generate(request, on_delta, on_status, lambda: draft.cancel_requested)
        total_ms = round((time.monotonic() - started) * 1000)
        elapsed = {**draft.elapsed, "total": round(total_ms / 1000, 2)}
        warnings = drafting.check(result.text, sample)
        attempts = 0 if result.cached else max(draft.attempts, 1)
        data = {"text": result.text, "provider": result.provider, "model": result.model,
                "usage": result.usage, "cost": result.cost, "cost_estimated": result.cost_estimated,
                "cached": result.cached, "elapsed": elapsed, "attempts": attempts,
                "fallback": draft.fallback, "warnings": warnings,
                "prompt_version": drafting.PROMPT_VERSION}
        done = _finish(draft, "done", "done", data, text=result.text, provider=result.provider,
                       model=result.model, usage=result.usage, cached=result.cached,
                       cost=result.cost, cost_estimated=result.cost_estimated, elapsed=elapsed,
                       warnings=warnings, attempts=attempts, prompt_version=drafting.PROMPT_VERSION)
        if done:
            log.info("draft.done", extra={**ids, "status": "done", "provider": result.provider,
                                          "model": result.model, "attempts": attempts,
                                          "cached": result.cached, "fallback": draft.fallback,
                                          "total_ms": total_ms, "cost": result.cost,
                                          "cost_estimated": result.cost_estimated,
                                          "prompt_version": drafting.PROMPT_VERSION,
                                          "text_chars": len(result.text)})
    except Cancelled:
        if _finish(draft, "cancelled", "cancelled", {}, text=draft.text):
            log.info("draft.cancelled", extra={**ids, "status": "cancelled", "attempts": draft.attempts,
                                               "total_ms": round((time.monotonic() - started) * 1000),
                                               "cost": draft.cost, "cost_estimated": draft.cost_estimated})
    except ProviderError as exc:
        error = {"kind": exc.kind, "message": exc.message, "retryable": exc.retryable,
                 "request_id": rid, "draft_id": draft.draft_id, "partial": bool(exc.partial_text)}
        if exc.retry_after is not None:
            error["retry_after"] = round(exc.retry_after)
        if _finish(draft, "failed", "error", error, error=error):
            log.error("draft.failed", extra={**ids, "status": "failed", "kind": exc.kind,
                                             "retryable": exc.retryable, "attempts": draft.attempts,
                                             "total_ms": round((time.monotonic() - started) * 1000),
                                             "cost": draft.cost, "cost_estimated": draft.cost_estimated,
                                             "detail": exc.detail})
    except Exception:  # noqa: BLE001
        log.exception("draft.crashed", extra=ids)
        error = {"kind": "internal", "retryable": False, "request_id": rid,
                 "draft_id": draft.draft_id,
                 "message": "Внутрішня помилка застосунку. Номер запиту дозволяє знайти її в журналі.",
                 "partial": bool(draft.text)}
        _finish(draft, "failed", "error", error, error=error)
    finally:
        _finish(draft, "failed", "error",
                {"kind": "internal", "retryable": False, "request_id": rid, "draft_id": draft.draft_id,
                 "message": "Генерацію завершено несподівано. Спробуйте ще раз.",
                 "partial": bool(draft.text)},
                error={"kind": "internal", "retryable": False, "request_id": rid,
                       "draft_id": draft.draft_id, "message": "Генерацію завершено несподівано.",
                       "partial": bool(draft.text)})


def start(sample: dict, client: str, fresh: bool = False) -> Draft:
    """Створити чернетку для звернення `sample` і запустити генерацію у фоні.
    Ідентифікатор HTTP-запиту береться з контексту й передається явно."""
    draft = new_draft(sample["id"], client)
    draft.http_request_id = telemetry.request_id_var.get()
    draft.fresh = fresh
    threading.Thread(target=_run, args=(draft, sample), name=f"draft-{draft.draft_id}",
                     daemon=True).start()
    return draft


def cancel(draft_id: str) -> Draft:
    """Попросити зупинитися. Невідома — `NotFound`; вже завершена — `Conflict`."""
    with _changed:
        draft = _drafts.get(draft_id)
        if draft is None:
            raise NotFound(draft_id)
        if draft.status in TERMINAL:
            raise Conflict(draft.status)
        draft.cancel_requested = True
        _changed.notify_all()
    return draft
