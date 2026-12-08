"""Шлюз до моделі: єдиний шлях, яким застосунок звертається до провайдера.

З ПР10 — таймаути (на спробу, на бездіяльність у streaming, на весь
запит), повтори лише для тимчасових збоїв, одночасність, запасний варіант,
скасування. ПР11 додає:

* кеш: перед першою спробою `cache.get`; влучання — результат без звернення
  до провайдера і без списання бюджету. Промах — після вдалої генерації
  основного провайдера `cache.put`. `fresh` оминає читання (кнопка
  «Повторити»);
* бюджет: `budget.check` після отримання місця в черзі й перед кожним
  звертанням до провайдера (не перед кешем). Вичерпано — `ProviderError`
  видів `budget`: без повторів і без запасного варіанта; `budget.record`
  після кожного звертання, що дійшло до провайдера, — включно зі збоями й
  скасуваннями, бо токени вже витрачено;
* вартість: `costs.estimate` після кожного звертання; `Result.cost`,
  `Result.cost_estimated` — сума за всі звертання запиту;
* журнал: подія `llm.attempt` на кожну спробу (рівні: INFO штатне,
  WARNING повтор і запасний варіант, ERROR остаточний збій), `llm.retry`,
  `llm.fallback`, `cache.hit`, `cache.bypass`. Ні тексту, ні ключа.

Рішення про таймаути, повтори й семафор — як у ПР10 (див. ПОЯСНЕННЯ).
"""

import logging
import math
import os
import queue
import random
import threading
import time
from dataclasses import replace
from typing import Callable

from dotenv import load_dotenv

from . import budget, cache, costs
from .providers.base import Cancelled, Provider, ProviderError, Request, Result
from .providers.mock import MockProvider
from .providers.openai_compat import OpenAICompatProvider

load_dotenv()
log = logging.getLogger("app.gateway")

# Скільки секунд має лишитися бюджету, щоб починати ще одну спробу.
MIN_ATTEMPT_BUDGET = 2.0
POLL = 0.05

_sem_lock = threading.Lock()
_sem: threading.BoundedSemaphore | None = None
_sem_size: int | None = None


def _f(name: str, default: str) -> float:
    return float(os.getenv(name, default))


def _i(name: str, default: str) -> int:
    return int(os.getenv(name, default))


def cfg() -> dict:
    """Чинні налаштування шлюзу. Читаються на кожному виклику. Ключа тут
    немає і бути не може."""
    return {
        "provider": os.getenv("LLM_PROVIDER", "openai"),
        "fallback": os.getenv("LLM_FALLBACK", "none"),
        "model": os.getenv("LLM_MODEL", ""),
        "timeout": _f("LLM_TIMEOUT", "20"),
        "idle_timeout": _f("LLM_IDLE_TIMEOUT", "8"),
        "total_timeout": _f("LLM_TOTAL_TIMEOUT", "45"),
        "max_attempts": _i("LLM_MAX_ATTEMPTS", "3"),
        "backoff_base": _f("LLM_BACKOFF_BASE", "0.5"),
        "backoff_max": _f("LLM_BACKOFF_MAX", "8"),
        "max_concurrent": _i("LLM_MAX_CONCURRENT", "2"),
        "slot_wait": _f("LLM_SLOT_WAIT", "10"),
        "temperature": _f("LLM_TEMPERATURE", "0.3"),
        "max_tokens": _i("LLM_MAX_TOKENS", "600"),
    }


def settings() -> dict:
    return cfg()


def _semaphore(size: int) -> threading.BoundedSemaphore:
    global _sem, _sem_size
    with _sem_lock:
        if _sem is None or _sem_size != size:
            _sem = threading.BoundedSemaphore(size)
            _sem_size = size
        return _sem


def make_provider(name: str, c: dict | None = None) -> Provider:
    """`mock` — підставний. `openai` — справжній з `LLM_MODEL`; без ключа —
    підставний з попередженням. Інша назва — той самий доступ, інша модель."""
    c = c or cfg()
    if name == "mock":
        return MockProvider()
    if name in ("", "none"):
        raise ValueError("провайдера не задано")
    api_key = os.getenv("LLM_API_KEY", "")
    if name == "openai" and not api_key:
        log.warning("llm.no_key", extra={"detail": "LLM_API_KEY порожній: працює mock"})
        return MockProvider()
    model = c["model"] if name == "openai" else name
    return OpenAICompatProvider(
        base_url=os.getenv("LLM_BASE_URL", ""),
        api_key=api_key,
        model=model,
        timeout=c["timeout"],
        idle_timeout=c["idle_timeout"],
    )


def _model_of(provider: Provider) -> str:
    return str(getattr(provider, "model", "") or "")


def _prompt_text(request: Request) -> str:
    return "\n".join(str(m.get("content", "")) for m in request.messages)


def _pump(provider: Provider, request: Request, q: queue.Queue, stop: threading.Event) -> None:
    """Робітник: читає потік провайдера і складає фрагменти в чергу."""
    it = None
    try:
        it = provider.stream(request)
        for chunk in it:
            if stop.is_set():
                return
            q.put(("chunk", chunk))
        q.put(("end", None))
    except ProviderError as exc:
        q.put(("error", exc))
    except Exception as exc:  # noqa: BLE001
        log.exception("llm.unexpected", extra={"provider": provider.name})
        q.put(("error", ProviderError("unknown", "Внутрішня помилка під час звернення до моделі.",
                                      retryable=False, detail=repr(exc))))
    finally:
        close = getattr(it, "close", None)
        if close is not None:
            try:
                close()
            except Exception:  # noqa: BLE001
                pass


def _attempt(provider: Provider, request: Request, c: dict, deadline: float,
             on_delta: Callable[[str], None], on_status: Callable[[dict], None],
             is_cancelled: Callable[[], bool]) -> Result:
    """Одна спроба з трьома таймаутами. Підіймає `ProviderError` або
    `Cancelled`, у обох випадках — з `partial_text`, щоб шлюз порахував
    вартість уже витрачених токенів."""
    q: queue.Queue = queue.Queue()
    stop = threading.Event()
    started = time.monotonic()
    last = started
    first_at: float | None = None
    parts: list[str] = []
    usage: dict | None = None
    finish: str | None = None

    threading.Thread(target=_pump, args=(provider, request, q, stop),
                     name=f"pump-{provider.name}", daemon=True).start()
    try:
        while True:
            now = time.monotonic()
            if is_cancelled():
                raise Cancelled()
            if now >= deadline:
                raise ProviderError("timeout", "Відповідь не встигла прийти за відведений час.",
                                    retryable=True, detail="весь запит: бюджет часу вичерпано")
            limit = c["idle_timeout"] if first_at is not None else c["timeout"]
            if now - last > limit:
                where = "бездіяльність між фрагментами" if first_at is not None else "перший фрагмент"
                raise ProviderError("timeout", "Провайдер замовк.", retryable=True,
                                    detail=f"таймаут: {where} > {limit:g} с")
            try:
                kind, payload = q.get(timeout=POLL)
            except queue.Empty:
                continue
            last = time.monotonic()
            if kind == "chunk":
                if payload.text:
                    if first_at is None:
                        first_at = time.monotonic()
                        on_status({"first_token": round(first_at - started, 3)})
                    parts.append(payload.text)
                    on_delta(payload.text)
                if payload.usage:
                    usage = payload.usage
                if payload.finish_reason:
                    finish = payload.finish_reason
            elif kind == "error":
                raise payload
            else:  # end
                break
    except (ProviderError, Cancelled) as exc:
        exc.partial_text = "".join(parts)
        exc.usage = usage
        raise
    finally:
        stop.set()

    text = "".join(parts)
    if not text:
        err = ProviderError("unavailable", "Модель повернула порожню відповідь.",
                            retryable=True, detail="порожній текст у потоці")
        raise err
    return Result(text=text, provider=provider.name, model=_model_of(provider),
                  usage=usage, finish_reason=finish,
                  elapsed=round(time.monotonic() - started, 3))


def _acquire(sem: threading.BoundedSemaphore, wait: float,
             is_cancelled: Callable[[], bool]) -> bool:
    until = time.monotonic() + wait
    while True:
        if is_cancelled():
            raise Cancelled()
        if sem.acquire(timeout=POLL):
            return True
        if time.monotonic() >= until:
            return False


def _pause_for(err: ProviderError, attempt: int, c: dict, deadline: float) -> float | None:
    """Пауза перед повтором або None, якщо вона не вміщується в бюджет."""
    remaining = deadline - time.monotonic()
    if err.retry_after is not None:
        wait = err.retry_after
    else:
        base = min(c["backoff_max"], c["backoff_base"] * 2 ** (attempt - 1))
        wait = base * random.uniform(0.5, 1.5)
    if wait + MIN_ATTEMPT_BUDGET > remaining:
        return None
    return wait


def _sleep(seconds: float, is_cancelled: Callable[[], bool]) -> None:
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if is_cancelled():
            raise Cancelled()
        time.sleep(min(POLL, max(0.0, until - time.monotonic())))


class _Totals:
    """Сума за запит: вартість, оцінка, токени за всі звертання."""

    def __init__(self) -> None:
        self.cost = 0.0
        self.estimated = False
        self.usage: dict | None = None

    def add(self, cost: float | None, estimated: bool, usage: dict | None) -> None:
        self.cost = round(self.cost + (cost or 0.0), 8)
        self.estimated = self.estimated or estimated
        if usage:
            base = self.usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            self.usage = {k: base.get(k, 0) + (usage.get(k) or 0)
                          for k in ("prompt_tokens", "completion_tokens", "total_tokens")}


def _account(provider: Provider, request: Request, *, attempt: int, fallback: bool,
             status: str, totals: _Totals, on_status: Callable[[dict], None],
             usage: dict | None, text: str, log_fields: dict, level: int, msg: str = "llm.attempt") -> None:
    """Порахувати вартість звертання, зарахувати в бюджет і записати в журнал.

    Звертання дійшло до провайдера, тож оплачено вхід — навіть коли вихід
    обірвався. Якщо usage немає, вартість оцінюється за довжиною тексту.
    """
    cost, estimated = costs.estimate(usage, provider=provider.name, model=_model_of(provider),
                                     text=text, prompt_text=_prompt_text(request))
    budget.record(cost)
    totals.add(cost, estimated, usage)
    on_status({"phase": "cost", "cost": cost, "estimated": estimated})
    log.log(level, msg, extra={
        **log_fields,
        "attempt": attempt,
        "provider": provider.name,
        "model": _model_of(provider),
        "fallback": fallback,
        "status": status,
        "tokens_in": (usage or {}).get("prompt_tokens"),
        "tokens_out": (usage or {}).get("completion_tokens"),
        "cached_tokens": (usage or {}).get("cached_tokens"),
        "cost": cost,
        "cost_estimated": estimated,
        "partial_chars": len(text),
        "prompt_version": request.metadata.get("prompt_version"),
    })


def _run_chain(provider: Provider, request: Request, c: dict, deadline: float,
               on_delta: Callable[[str], None], on_status: Callable[[dict], None],
               is_cancelled: Callable[[], bool], totals: _Totals, fallback: bool = False) -> Result:
    """Спроби одного провайдера: черга, бюджет, спроба, облік, пауза, повтор."""
    md = request.metadata
    ids = {"draft_id": md.get("draft_id"), "request_id": md.get("http_request_id")}
    last: ProviderError | None = None
    for attempt in range(1, c["max_attempts"] + 1):
        if is_cancelled():
            raise Cancelled()
        remaining = deadline - time.monotonic()
        if remaining < MIN_ATTEMPT_BUDGET:
            raise last or ProviderError("timeout", "Не встигли відповісти за відведений час.",
                                        retryable=True, detail="бюджет часу до спроби вичерпано")

        on_status({"phase": "queue", "attempt": attempt, "provider": provider.name,
                   "fallback": fallback})
        queued_at = time.monotonic()
        sem = _semaphore(c["max_concurrent"])
        if not _acquire(sem, min(c["slot_wait"], remaining), is_cancelled):
            log.warning("llm.busy", extra={**ids, "attempt": attempt, "provider": provider.name,
                                           "queue_wait_ms": round((time.monotonic() - queued_at) * 1000)})
            raise ProviderError("busy", "Сервіс зайнятий: забагато одночасних чернеток. "
                                        "Спробуйте за хвилину.", retryable=True, retry_after=5,
                                detail=f"семафор {c['max_concurrent']} зайнятий довше {c['slot_wait']:g} с")

        queue_wait_ms = round((time.monotonic() - queued_at) * 1000)
        first = {"ms": None}

        def status_hook(info: dict) -> None:
            if "first_token" in info:
                first["ms"] = round(info["first_token"] * 1000)
            on_status(info)

        result: Result | None = None
        err: ProviderError | None = None
        started = time.monotonic()
        try:
            try:
                budget.check()
            except budget.BudgetExceeded as exc:
                raise ProviderError(
                    "budget",
                    f"Денний ліміт витрат вичерпано. Нові чернетки будуть доступні після {exc.resets_at} UTC.",
                    retryable=False, retry_after=exc.seconds,
                    detail=f"бюджет: {exc.spent:.6f} з {exc.limit:.2f} USD") from exc
            on_status({"phase": "attempt", "attempt": attempt, "max_attempts": c["max_attempts"],
                       "provider": provider.name, "fallback": fallback})
            req = replace(request, metadata={**md, "attempt": attempt})
            result = _attempt(provider, req, c, deadline, on_delta, status_hook, is_cancelled)
        except ProviderError as exc:
            err = exc
        except Cancelled as exc:
            _account(provider, request, attempt=attempt, fallback=fallback, status="cancelled",
                     totals=totals, on_status=on_status, usage=exc.usage, text=exc.partial_text,
                     log_fields={**ids, "queue_wait_ms": queue_wait_ms,
                                 "duration_ms": round((time.monotonic() - started) * 1000),
                                 "first_token_ms": first["ms"]},
                     level=logging.INFO)
            raise
        finally:
            sem.release()  # місце звільняємо до паузи, а не після неї

        duration_ms = round((time.monotonic() - started) * 1000)
        if result is not None:
            _account(provider, request, attempt=attempt, fallback=fallback, status="ok",
                     totals=totals, on_status=on_status, usage=result.usage, text=result.text,
                     log_fields={**ids, "queue_wait_ms": queue_wait_ms, "duration_ms": duration_ms,
                                 "first_token_ms": first["ms"]},
                     level=logging.INFO)
            return result

        assert err is not None
        last = err
        charged = err.kind != "budget"  # бюджет відмовив до звертання — нічого не витрачено
        retry = (err.retryable and err.partial_text == "" and attempt < c["max_attempts"]
                 and err.kind != "budget")
        wait = _pause_for(err, attempt, c, deadline) if retry else None
        if charged:
            _account(provider, request, attempt=attempt, fallback=fallback, status="error",
                     totals=totals, on_status=on_status, usage=err.usage, text=err.partial_text,
                     log_fields={**ids, "kind": err.kind, "retryable": err.retryable,
                                 "queue_wait_ms": queue_wait_ms, "duration_ms": duration_ms,
                                 "first_token_ms": first["ms"], "detail": err.detail},
                     level=logging.WARNING if wait is not None else logging.ERROR)
        if wait is None:
            raise err
        log.warning("llm.retry", extra={**ids, "attempt": attempt, "provider": provider.name,
                                        "after_kind": err.kind, "wait_s": round(wait, 2)})
        on_status({"phase": "backoff", "attempt": attempt, "provider": provider.name,
                   "retry_in": round(wait, 1), "after": err.kind, "fallback": fallback})
        _sleep(wait, is_cancelled)
    raise last  # pragma: no cover


def generate(request: Request, on_delta: Callable[[str], None],
             on_status: Callable[[dict], None], is_cancelled: Callable[[], bool]) -> Result:
    """Згенерувати відповідь: кеш → бюджет → спроби → запасний варіант.

    `on_status` отримує `{"phase": ...}` (queue, attempt, backoff, fallback,
    cost, cache), `{"first_token": секунди}` і `{"cost": ..., "estimated": ...}`.
    Повертає `Result` (з `cached=True`, якщо взято з кешу) або підіймає
    `ProviderError` чи `Cancelled`.
    """
    c = cfg()
    md = request.metadata
    ids = {"draft_id": md.get("draft_id"), "request_id": md.get("http_request_id")}
    deadline = time.monotonic() + c["total_timeout"]
    primary = make_provider(c["provider"], c)
    pv = str(md.get("prompt_version", ""))

    key = cache.make_key(request, pv, primary.name, _model_of(primary))
    if md.get("fresh"):
        cache.note_bypass()
        log.info("cache.bypass", extra={**ids, "cache_key": key[:12]})
    elif cache.enabled():
        hit = cache.get(key)
        if hit is not None:
            on_status({"phase": "cache"})
            on_delta(hit.text)
            log.info("cache.hit", extra={**ids, "cache_key": key[:12], "provider": hit.provider,
                                         "model": hit.model, "saved_cost": hit.cost,
                                         "prompt_version": pv})
            return replace(hit, cached=True, cost=0.0, cost_estimated=False, usage=None, elapsed=0.0)
        log.info("cache.miss", extra={**ids, "cache_key": key[:12]})

    totals = _Totals()
    try:
        result = _run_chain(primary, request, c, deadline, on_delta, on_status, is_cancelled, totals)
    except ProviderError as err:
        if err.partial_text or err.kind in ("busy", "budget"):
            raise
        if c["fallback"] in ("none", "", c["provider"]):
            raise
        try:
            fb = make_provider(c["fallback"], c)
        except ValueError:
            raise err
        log.warning("llm.fallback", extra={**ids, "reason": err.kind, "provider": fb.name})
        on_status({"phase": "fallback", "fallback": True, "provider": fb.name,
                   "reason": err.kind, "attempt": 1})
        result = _run_chain(fb, request, c, deadline, on_delta, on_status, is_cancelled, totals,
                            fallback=True)

    final = replace(result, cost=totals.cost, cost_estimated=totals.estimated,
                    usage=totals.usage or result.usage, cached=False)
    # Кешуємо лише повну відповідь основного провайдера: запасний варіант —
    # не те, що оператор просив; обрізана відповідь (length) — не повна.
    if result.provider == primary.name and result.text and result.finish_reason in (None, "stop"):
        cache.put(key, final)
    return final
