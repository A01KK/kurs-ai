"""Шлюз до моделі: єдиний шлях, яким застосунок звертається до провайдера.

Рішення (коротко; обґрунтування — у ПОЯСНЕННЯ_РІШЕНЬ.md):

Три таймаути.
* `LLM_TIMEOUT` — на спробу: скільки чекати від початку спроби до першого
  фрагмента. Ловить і зависле зʼєднання, і провайдера, що мовчить.
* `LLM_IDLE_TIMEOUT` — після першого фрагмента: скільки може минути між
  фрагментами. Ловить потік, який замовк посеред тексту.
* `LLM_TOTAL_TIMEOUT` — на весь запит разом зі спробами, паузами і чергою.
  Спроба не починається, якщо до кінця бюджету менше `MIN_ATTEMPT_BUDGET`.

Щоб таймаути працювали навіть тоді, коли провайдер повністю замовк,
споживання потоку йде в окремому робітнику, а шлюз читає чергу з
таймаутом. Робітника, який уже не потрібен, зупиняє прапорець `stop`; він
закриває потік провайдера при наступному фрагменті.

Повтори.
* повторюємо лише `retryable`-збої (таймаут, 429, 5xx, обрив). Auth і
  bad_request не повторюються, навіть якщо хтось помилково позначив їх.
* після першого показаного фрагмента автоповтору немає: текст, який
  бачить оператор, не стирається. Збій віддається як `error` з
  `partial_text` — оператор бачить частину й може натиснути «Повторити».
* пауза: `retry_after` провайдера, якщо він вміщується в бюджет; інакше
  `min(BACKOFF_MAX, BACKOFF_BASE * 2**(n-1)) * uniform(0.5, 1.5)`. Якщо
  пауза не вміщується в бюджет — відмова, а не довге очікування.

Одночасність. `LLM_MAX_CONCURRENT` — семафор на весь застосунок, на одне
звертання до провайдера (спробу). Місця немає — чекаємо до
`LLM_SLOT_WAIT` секунд (і не довше за бюджет), далі — збій `busy`.

Запасний варіант. Вмикається після остаточного збою основного провайдера,
крім `busy` (черга — не збій провайдера) і крім збою з уже показаним
текстом. Результат позначається `fallback=True`.

Скасування. Прапорець `is_cancelled` опитується між фрагментами, під час
черги та під час пауз. Скасування — `Cancelled`, а не `ProviderError`.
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

from .providers.base import Cancelled, Provider, ProviderError, Request, Result
from .providers.mock import MockProvider
from .providers.openai_compat import OpenAICompatProvider

load_dotenv()
log = logging.getLogger("gateway")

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
    """`mock` — підставний. `openai` — справжній з `LLM_MODEL`. Інша назва
    — той самий доступ (адреса, ключ), але ця назва як модель: так
    працює запасний варіант «інша модель»."""
    c = c or cfg()
    if name == "mock":
        return MockProvider()
    if name in ("", "none"):
        raise ValueError("провайдера не задано")
    api_key = os.getenv("LLM_API_KEY", "")
    if name == "openai" and not api_key:
        # Без ключа застосунок має працювати: відповідає підставний провайдер.
        # У полі provider чернетки буде «mock» — оператор бачить, хто відповів.
        log.warning("LLM_API_KEY порожній: замість справжнього провайдера працює mock")
        return MockProvider()
    model = c["model"] if name == "openai" else name
    return OpenAICompatProvider(
        base_url=os.getenv("LLM_BASE_URL", ""),
        api_key=api_key,
        model=model,
        timeout=c["timeout"],
        idle_timeout=c["idle_timeout"],
    )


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
    except Exception as exc:  # noqa: BLE001 — неочікуваний баг не має лишити потік мовчки
        log.exception("провайдер %s: непередбачений збій", provider.name)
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
    """Одна спроба: читає фрагменти з трьома таймаутами.
    Підіймає `ProviderError` (з `partial_text`) або `Cancelled`."""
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
                        on_status({"first_token": round(first_at - started, 2)})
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
    except ProviderError as exc:
        exc.partial_text = "".join(parts)
        raise
    finally:
        stop.set()  # робітник, якщо ще працює, закриє потік провайдера

    text = "".join(parts)
    if not text:
        raise ProviderError("unavailable", "Модель повернула порожню відповідь.",
                            retryable=True, detail="порожній текст у потоці")
    return Result(text=text, provider=provider.name, model=getattr(provider, "model", ""),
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
    """Скільки чекати перед повтором, або None, якщо пауза не вміщується."""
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


def _run_chain(provider: Provider, request: Request, c: dict, deadline: float,
               on_delta: Callable[[str], None], on_status: Callable[[dict], None],
               is_cancelled: Callable[[], bool], fallback: bool = False) -> Result:
    """Спроби одного провайдера: черга, спроба, пауза, повтор."""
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
        sem = _semaphore(c["max_concurrent"])
        if not _acquire(sem, min(c["slot_wait"], remaining), is_cancelled):
            raise ProviderError("busy", "Сервіс зайнятий: забагато одночасних чернеток. "
                                        "Спробуйте за хвилину.", retryable=True, retry_after=5,
                                detail=f"семафор {c['max_concurrent']} зайнятий довше {c['slot_wait']:g} с")

        on_status({"phase": "attempt", "attempt": attempt, "max_attempts": c["max_attempts"],
                   "provider": provider.name, "fallback": fallback})
        req = replace(request, metadata={**request.metadata, "attempt": attempt})
        err: ProviderError | None = None
        try:
            return _attempt(provider, req, c, deadline, on_delta, on_status, is_cancelled)
        except ProviderError as exc:
            err = exc
        finally:
            sem.release()  # місце звільняємо до паузи, а не після неї

        last = err
        log.warning("спроба %d/%d провайдер=%s: %s (%s)", attempt, c["max_attempts"],
                    provider.name, err.kind, err.detail)
        if err.partial_text:
            raise err  # текст уже показано — повтор стер би його
        if not err.retryable or attempt == c["max_attempts"]:
            raise err
        wait = _pause_for(err, attempt, c, deadline)
        if wait is None:
            log.warning("пауза не вміщується в бюджет: %s", err.retry_after)
            raise err
        on_status({"phase": "backoff", "attempt": attempt, "provider": provider.name,
                   "retry_in": round(wait, 1), "after": err.kind, "fallback": fallback})
        _sleep(wait, is_cancelled)
    raise last  # pragma: no cover — цикл завершується раніше


def generate(request: Request, on_delta: Callable[[str], None],
             on_status: Callable[[dict], None], is_cancelled: Callable[[], bool]) -> Result:
    """Згенерувати відповідь з таймаутами, спробами, одночасністю і
    запасним варіантом.

    `on_delta` — кожен фрагмент тексту. `on_status` — зміни стану:
    `{"phase": "queue"|"attempt"|"backoff", "attempt": n, ...}`,
    `{"first_token": секунди}`, `{"fallback": True, ...}`.
    `is_cancelled` опитується між фрагментами, у черзі й у паузах.

    Повертає `Result` або підіймає `ProviderError` (остаточний) чи
    `Cancelled`. Інших винятків назовні не виходить.
    """
    c = cfg()
    deadline = time.monotonic() + c["total_timeout"]
    primary = make_provider(c["provider"], c)
    try:
        return _run_chain(primary, request, c, deadline, on_delta, on_status, is_cancelled)
    except ProviderError as err:
        if err.partial_text or err.kind == "busy":
            raise
        if c["fallback"] in ("none", "", c["provider"]):
            raise
        try:
            fb = make_provider(c["fallback"], c)
        except ValueError:
            raise err
        log.warning("основний провайдер не впорався (%s); запасний варіант: %s",
                    err.kind, c["fallback"])
        on_status({"phase": "fallback", "fallback": True, "provider": fb.name,
                   "reason": err.kind, "attempt": 1})
        return _run_chain(fb, request, c, deadline, on_delta, on_status, is_cancelled,
                          fallback=True)
