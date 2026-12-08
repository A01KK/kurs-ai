"""Фонові задачі: чернетка генерується не в HTTP-запиті, а окремо.

`POST /api/drafts` повертається одразу з номером чернетки, робота триває у
фоновому потоці, події йдуть потоком `GET /api/drafts/{id}/events`. Так
чернетка не прив'язана до одного HTTP-зʼєднання: сторінку можна
перезавантажити, відкрити чернетку зі списку і побачити все, що сталося.

Рішення:

* один демон-потік на чернетку. Кількість одночасних звернень до
  провайдера обмежує семафор у шлюзі, тож потоки в очікуванні черги
  лишаються легкими; обмеження на клієнта (ліміт частоти) не дає створити
  їх багато.
* стан і події змінюються лише під замком `_changed`. Скасування теж
  бере цей замок, тож: або скасування прийшло раніше за `done` — тоді
  чернетка стає `cancelled`; або `done` уже стався — тоді `cancel`
  відмовляє з 409. Третього варіанта немає.
* жоден виняток не лишає чернетку в `queued`/`running`: є `except` для
  кожного виду збою і страхувальний `finally`.
* збій провайдера — подія `error` з `kind`, `message`, `retryable`,
  `request_id` (номер чернетки для журналу) і `partial`. Ключ, `detail`
  і слід стека на сторінку не потрапляють — вони в журналі сервера.
* реєстр у памʼяті. Зберігаємо останні `KEEP_DRAFTS` чернеток; старші
  завершені прибираємо. Незавершених ніколи не видаляємо. Перезапуск
  процесу стирає реєстр — це межа, яку треба назвати у висновках.
* вихід клієнта зі сторінки не зупиняє роботу: чернетка доробляється і
  лишається в реєстрі. Ціна — токени на одну відповідь (до `LLM_MAX_TOKENS`).

Подій, які розуміє сторінка: `status`, `delta`, `done`, `error`,
`cancelled`. Поля — див. `_publish` і `_run`.
"""

import datetime
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Iterator

from . import drafting, gateway
from .providers.base import Cancelled, ProviderError

log = logging.getLogger("drafts")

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
    """Стан однієї чернетки — те, що зберігається в реєстрі і йде на
    сторінку як знімок. `events` — журнал подій для потоку; у знімок не
    входить (лише кількість)."""

    draft_id: str
    request_id: str
    client: str
    status: str = "queued"
    text: str = ""
    attempts: int = 0
    provider: str | None = None
    model: str | None = None
    fallback: bool = False
    error: dict | None = None
    usage: dict | None = None
    elapsed: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    cancel_requested: bool = False
    created_at: str = ""
    updated_at: str = ""
    events: list[dict] = field(default_factory=list)


_drafts: dict[str, Draft] = {}
_order: list[str] = []  # нові першими
_lock = threading.Lock()
_changed = threading.Condition(_lock)


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def new_draft(request_id: str, client: str) -> Draft:
    """Створити чернетку зі статусом `queued` і зареєструвати її.
    Роботу не запускає — це справа `start`."""
    draft = Draft(draft_id=uuid.uuid4().hex[:8], request_id=request_id, client=client,
                  created_at=_now(), updated_at=_now())
    with _lock:
        _drafts[draft.draft_id] = draft
        _order.insert(0, draft.draft_id)
        _prune()
    return draft


def _prune() -> None:
    """Прибрати найстаріші завершені чернетки понад `KEEP_DRAFTS`. Незавершені
    не чіпаємо. Викликається під замком."""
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


def _publish(draft: Draft, event: str, data: dict | None = None, **fields) -> None:
    """Оновити поля чернетки і додати подію — одним кроком під замком."""
    with _changed:
        if draft.status in TERMINAL:
            return
        for key, value in fields.items():
            setattr(draft, key, value)
        draft.events.append({"id": len(draft.events) + 1, "event": event, "data": data or {}})
        draft.updated_at = _now()
        _changed.notify_all()


def _finish(draft: Draft, status: str, event: str, data: dict, **fields) -> bool:
    """Перевести чернетку в кінцевий статус. Другий виклик — no-op.

    Якщо скасування вже попросили, `done` стає `cancelled`: скасована
    чернетка не має стати завершеною, навіть якщо текст уже готовий.
    """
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
    """Сумісність зі заготовкою: додати подію без зміни полів."""
    _publish(draft, event, data)


def subscribe(draft_id: str, since: int = 0, heartbeat: float = 15.0) -> Iterator[dict | None]:
    """Віддавати події чернетки, починаючи з номера `since + 1`.

    Спершу — ті, що вже є, потім — нові в міру надходження. Завершується,
    коли чернетка в кінцевому статусі й усі події віддано, або коли
    чернетки немає. Якщо подій немає довше за `heartbeat` секунд, віддає
    `None`: веб-рівень надсилає порожній коментар, щоб зʼєднання не
    закрив проксі і щоб помітити, що клієнт відключився.
    """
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
    if "first_token" in info:
        return f"перший фрагмент за {info['first_token']} с"
    return ""


def _run(draft: Draft, sample: dict) -> None:
    """Фонова робота: від замовлення до кінцевого статусу. Не винятки —
    тільки події."""
    started = time.monotonic()
    log.info("чернетка %s: звернення %s, клієнт %s", draft.draft_id, draft.request_id, draft.client)

    def on_delta(text: str) -> None:
        _publish(draft, "delta", {"text": text}, text=draft.text + text)

    def on_status(info: dict) -> None:
        phase = info.get("phase")
        status = "queued" if phase == "queue" else "running"
        payload = {**info, "status": status, "detail": _detail(info)}
        fields: dict = {"status": status}
        if phase == "attempt":
            fields["attempts"] = draft.attempts + 1  # рахуємо звернення до провайдера
        if "provider" in info:
            fields["provider"] = info["provider"]
        if info.get("fallback"):
            fields["fallback"] = True
        if "first_token" in info:
            fields["elapsed"] = {**draft.elapsed, "first_token": info["first_token"]}
        log.info("чернетка %s: %s", draft.draft_id, payload["detail"] or phase)
        _publish(draft, "status", payload, **fields)

    _publish(draft, "status", {"status": "queued", "phase": "queue", "detail": "у черзі"},
             status="queued")
    try:
        request = drafting.build_request(sample)
        result = gateway.generate(request, on_delta, on_status, lambda: draft.cancel_requested)
        total = round(time.monotonic() - started, 2)
        elapsed = {**draft.elapsed, "total": total}
        warnings = drafting.check(result.text, sample)
        data = {"text": result.text, "provider": result.provider, "model": result.model,
                "usage": result.usage, "elapsed": elapsed, "attempts": draft.attempts,
                "fallback": draft.fallback, "warnings": warnings}
        _finish(draft, "done", "done", data, text=result.text, provider=result.provider,
                model=result.model, usage=result.usage, elapsed=elapsed, warnings=warnings)
        log.info("чернетка %s: %s, спроб %d, %.2f с%s", draft.draft_id, result.provider,
                 draft.attempts, total, " (запасний)" if draft.fallback else "")
    except Cancelled:
        _finish(draft, "cancelled", "cancelled", {}, text=draft.text)
        log.info("чернетка %s: скасовано", draft.draft_id)
    except ProviderError as exc:
        error = {"kind": exc.kind, "message": exc.message, "retryable": exc.retryable,
                 "request_id": draft.draft_id, "partial": bool(exc.partial_text)}
        if exc.retry_after is not None:
            error["retry_after"] = round(exc.retry_after)
        log.error("чернетка %s: збій %s, %s", draft.draft_id, exc.kind, exc.detail)
        _finish(draft, "failed", "error", error, error=error)
    except Exception:  # noqa: BLE001 — неочікуваний баг: чернетка все одно має завершитися
        log.exception("чернетка %s: непередбачений збій", draft.draft_id)
        error = {"kind": "internal", "retryable": False, "request_id": draft.draft_id,
                 "message": "Внутрішня помилка застосунку. Номер запиту дозволяє знайти її в журналі.",
                 "partial": bool(draft.text)}
        _finish(draft, "failed", "error", error, error=error)
    finally:
        # Страхувальна сітка: жодна чернетка не лишиться в `running` після виходу.
        _finish(draft, "failed", "error",
                {"kind": "internal", "retryable": False, "request_id": draft.draft_id,
                 "message": "Генерацію завершено несподівано. Спробуйте ще раз.",
                 "partial": bool(draft.text)},
                error={"kind": "internal", "retryable": False, "request_id": draft.draft_id,
                       "message": "Генерацію завершено несподівано.", "partial": bool(draft.text)})


def start(sample: dict, client: str) -> Draft:
    """Створити чернетку для звернення `sample` і запустити генерацію у
    фоні. Повертає чернетку одразу — найімовірніше, ще `queued`."""
    draft = new_draft(sample["id"], client)
    threading.Thread(target=_run, args=(draft, sample), name=f"draft-{draft.draft_id}",
                     daemon=True).start()
    return draft


def cancel(draft_id: str) -> Draft:
    """Попросити фонову роботу зупинитися. Повертає чернетку (статус ще
    `running`, доки робота не побачить прапорець).

    Невідома чернетка — `NotFound` (404). Вже завершена — `Conflict` (409):
    скасовувати нічого, і повторного виконання тут немає.
    """
    with _changed:
        draft = _drafts.get(draft_id)
        if draft is None:
            raise NotFound(draft_id)
        if draft.status in TERMINAL:
            raise Conflict(draft.status)
        draft.cancel_requested = True
        _changed.notify_all()
    return draft
