"""Денний ліміт витрат: скільки застосунок може витратити за добу.

Обмеження частоти з ПР10 рахує запити за хвилину і не завадить
витратити місячний бюджет рівномірним потоком. Тут рахуються гроші за
день на весь застосунок. Ліній дві: мʼяка — попередження на частці
`WARN_AT` (оператор бачить, журнал отримує `WARNING`), жорстка —
відмова після вичерпання.

Модуль знає лише суму, ліміт і день. Шлюз (`app/gateway.py`) викликає
`check()` перед платним звертанням до провайдера і `record(cost)`
після нього; веб-рівень показує `status()` на сторінці.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* де перевіряти: перед кожним платним викликом у шлюзі — обовʼязково
  (влучання в кеш безкоштовне й перевірки не потребує); чи ще й до
  запуску фонової роботи, щоб оператор дізнався одразу, а не подією
  через секунду;
* що з двома одночасними викликами на залишок бюджету: обидва пройдуть
  перевірку. Резервувати очікувану вартість наперед і уточнювати після
  — чи змиритися з невеликим перевищенням;
* стан на диску: лічильник у памʼяті обнулюється з перезапуском — і
  перезапуск «поповнює» бюджет. Файл у `state/` з датою і сумою,
  атомарний запис, як у ПР9;
* межа доби: за яким часом — локальним чи UTC; коли саме відновлюється
  ліміт і як це сказати операторові (`resets_at`);
* чернетка, яка вже генерується, коли бюджет вичерпався посеред неї:
  дати завершити чи перервати;
* вартість `None` (не визначено): рахувати як нуль, як оцінку, чи
  відмовляти, бо не знаємо, скільки витратили.
"""

import datetime
import json
import logging
import os
import threading
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger("app.budget")

# Рішення (див. ПОЯСНЕННЯ): день — UTC; перевірка перед кожним платним
# звертанням; облік — після кожного звертання, включно зі збоєм; сума —
# файл у state/, атомарний запис; без резервування — два одночасні виклики
# на останню копійку можуть перевищити ліміт на одне звертання.


class BudgetExceeded(Exception):
    """Денний ліміт вичерпано. `resets_at` — коли ліміт відновиться (UTC)."""

    def __init__(self, resets_at: str, seconds: float, spent: float, limit: float) -> None:
        super().__init__(f"денний ліміт витрат вичерпано ({spent:.4f} з {limit:.2f} USD)")
        self.resets_at = resets_at
        self.seconds = seconds
        self.spent = spent
        self.limit = limit


_lock = threading.Lock()
_state: dict | None = None


def _limit() -> float:
    return float(os.getenv("BUDGET_DAILY_USD", "1.00"))


def _warn_at() -> float:
    return float(os.getenv("BUDGET_WARN_AT", "0.8"))


def _file() -> Path | None:
    raw = os.getenv("BUDGET_FILE", "state/budget.json")
    return Path(raw) if raw else None


def _today() -> str:
    return datetime.datetime.now(datetime.timezone.utc).date().isoformat()


def _next_reset() -> tuple[str, float]:
    now = datetime.datetime.now(datetime.timezone.utc)
    tomorrow = (now + datetime.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return tomorrow.isoformat(timespec="minutes"), (tomorrow - now).total_seconds()


def settings() -> dict:
    """Чинні налаштування — для сторінки й журналу."""
    return {"daily_usd": _limit(), "warn_at": _warn_at(),
            "file": _file().as_posix() if _file() else None, "timezone": "UTC"}


def _load() -> dict:
    global _state
    if _state is not None:
        return _state
    path = _file()
    state = {"day": _today(), "spent": 0.0, "warned": False}
    if path and path.exists():
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(stored, dict):
                state.update({k: stored[k] for k in ("day", "spent", "warned") if k in stored})
        except (OSError, ValueError):
            log.error("budget.load_failed", extra={"file": path.as_posix()})
    _state = state
    return _state


def _roll(state: dict) -> None:
    """Новий день — лічильник нуля. Викликається під замком."""
    if state.get("day") != _today():
        state["day"] = _today()
        state["spent"] = 0.0
        state["warned"] = False


def _save(state: dict) -> None:
    path = _file()
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)  # атомарно: або старий файл, або новий


def check(expected_cost: float | None = None) -> None:
    """Перевірити, чи можна ще платити. Піднімає `BudgetExceeded`, якщо
    витрачено все. `expected_cost` — довідково, у журналі; резервування
    немає (див. рішення вище)."""
    limit = _limit()
    if limit <= 0:
        return
    with _lock:
        state = _load()
        _roll(state)
        spent = float(state["spent"])
    if spent >= limit:
        resets_at, seconds = _next_reset()
        raise BudgetExceeded(resets_at, seconds, spent, limit)


def record(cost: float | None) -> None:
    """Зарахувати вартість звертання. `None` — не визначено: зарахувати нуль
    (такого не має бути: шлюз завжди передає оцінку)."""
    amount = float(cost or 0.0)
    with _lock:
        state = _load()
        _roll(state)
        state["spent"] = round(float(state["spent"]) + amount, 8)
        limit = _limit()
        crossed = (limit > 0 and not state.get("warned")
                   and state["spent"] >= limit * _warn_at())
        if crossed:
            state["warned"] = True
        _save(state)
        spent = state["spent"]
    if crossed:
        log.warning("budget.warn", extra={"spent_usd": round(spent, 6), "limit_usd": limit,
                                          "warn_at": _warn_at()})


def status() -> dict:
    """Стан для `GET /api/usage` і сторінки."""
    limit = _limit()
    with _lock:
        state = _load()
        _roll(state)
        spent = round(float(state["spent"]), 6)
    resets_at, _ = _next_reset()
    if limit <= 0:
        return {"day": state["day"], "spent": spent, "limit": None, "remaining": None,
                "warning": False, "exceeded": False, "resets_at": resets_at}
    return {
        "day": state["day"],
        "spent": spent,
        "limit": limit,
        "remaining": round(max(limit - spent, 0.0), 6),
        "warning": spent >= limit * _warn_at(),
        "exceeded": spent >= limit,
        "resets_at": resets_at,
    }
