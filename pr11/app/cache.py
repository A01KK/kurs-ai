"""Кеш відповідей: однакове питання — одна оплата.

Повтори беруться звідусіль: «Повторити» без правок, пʼять натискань
поспіль, двоє операторів над одним зверненням. Кеш повертає готовий
результат, не звертаючись до провайдера, — і це видно операторові,
журналу й бюджету.

Модуль знає `Request` і `Result` з контракту провайдера і більше
нічого: ані хто питає, ані навіщо. Шлюз (`app/gateway.py`) перед
першою спробою питає `get(make_key(...))`, після вдалої генерації
кладе `put`; прапорець `fresh` у `Request.metadata` каже кеш оминути.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* що входить у ключ: усе, що впливає на відповідь (провайдер, модель,
  версія prompt, повідомлення, температура, `max_tokens`), і нічого з
  того, що не впливає (клієнт, номер чернетки, час). Канонічне подання
  — `json.dumps(..., sort_keys=True)` → `hashlib.sha256`;
* термін життя: факти звернення змінюються; що таке «застаріло» для
  чернетки — година, день? Коли видаляти прострочене — при читанні чи
  окремо;
* сховище: словник у памʼяті (зникає з перезапуском) чи файл JSON у
  `state/` (переживає, але потребує обмеження розміру й атомарного
  запису). Що робити, коли записів більше за `MAX_ENTRIES`;
* що кешувати: результат запасного варіанту? підставного провайдера?
  відповідь, у якій `finish_reason` не `stop`;
* `fresh` оминає читання — а запис? Нова чернетка після «Повторити»
  має замінити стару в кеші чи ні;
* пʼять однакових запитів одночасно промахнуться всі — чи має другий
  чекати на перший (обʼєднання запитів у польоті) і скільки;
* лічильники для `stats`: влучання, промахи, обходи, записів зараз;
  чи скидати їх із перезапуском.
"""

import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

from .providers.base import Request, Result

load_dotenv()
log = logging.getLogger("app.cache")

# Рішення: ключ = sha256 від канонічного JSON (провайдер, модель, версія
# prompt, повідомлення, температура, max_tokens). Клієнт, номер чернетки,
# час і метадані — не входять. Кешуємо лише успішну, завершену (stop)
# відповідь основного провайдера; запасний варіант і збої — ні.
# Пʼять однакових одночасних промахів не обʼєднуємо (див. висновки).

_lock = threading.Lock()
_entries: dict[str, dict] = {}
_stats = {"hits": 0, "misses": 0, "bypassed": 0, "writes": 0, "saved_usd": 0.0}
_loaded = False


def enabled() -> bool:
    return os.getenv("CACHE_ENABLED", "1") == "1"


def _ttl() -> float:
    return float(os.getenv("CACHE_TTL_SECONDS", "3600"))


def _max_entries() -> int:
    return int(os.getenv("CACHE_MAX_ENTRIES", "500"))


def _file() -> Path | None:
    raw = os.getenv("CACHE_FILE", "state/cache.json")
    return Path(raw) if raw else None


def settings() -> dict:
    """Чинні налаштування — для сторінки й журналу."""
    return {
        "enabled": enabled(),
        "ttl_seconds": _ttl(),
        "max_entries": _max_entries(),
        "file": _file().as_posix() if _file() else None,
    }


def _load() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    path = _file()
    if path and path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                _entries.update(data)
        except (OSError, ValueError):
            log.error("cache.load_failed", extra={"file": path.as_posix()})


def _save() -> None:
    path = _file()
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_entries, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def make_key(request: Request, prompt_version: str, provider: str, model: str) -> str:
    """Ключ кешу: однакові запити — однаковий ключ; будь-яка відмінність у
    тому, що впливає на відповідь, — інший ключ."""
    canonical = {
        "provider": provider,
        "model": model,
        "prompt_version": prompt_version,
        "messages": request.messages,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
    }
    blob = json.dumps(canonical, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def get(key: str) -> Result | None:
    """Результат за ключем, якщо він є й не прострочений; інакше `None`.
    Коли кеш вимкнено — завжди `None` і промах не лічиться."""
    if not enabled():
        return None
    with _lock:
        _load()
        entry = _entries.get(key)
        if entry is None or time.time() - entry["at"] > _ttl():
            if entry is not None:
                del _entries[key]
            _stats["misses"] += 1
            return None
        _stats["hits"] += 1
        _stats["saved_usd"] = round(_stats["saved_usd"] + float(entry.get("cost") or 0.0), 8)
        data = dict(entry["result"])
    return Result(**data)


def put(key: str, result: Result) -> None:
    """Зберегти результат. Коли кеш вимкнено — нічого не робити."""
    if not enabled() or not result.text:
        return
    with _lock:
        _load()
        _entries[key] = {"at": time.time(), "cost": result.cost,
                         "result": {**asdict(result), "cached": False}}
        # Витісняємо найстаріші, якщо переповнено.
        overflow = len(_entries) - _max_entries()
        if overflow > 0:
            for old in sorted(_entries, key=lambda k: _entries[k]["at"])[:overflow]:
                del _entries[old]
        _stats["writes"] += 1
        try:
            _save()
        except OSError:
            log.error("cache.save_failed", extra={"file": str(_file())})


def note_bypass() -> None:
    """Лічильник: запит оминув кеш за прапорцем `fresh`."""
    with _lock:
        _stats["bypassed"] += 1


def stats() -> dict:
    """Лічильники для `GET /api/usage` і сторінки. Скидаються з
    перезапуском процесу; записи кешу — ні (файл)."""
    with _lock:
        _load()
        return {
            "enabled": enabled(),
            "hits": _stats["hits"],
            "misses": _stats["misses"],
            "bypassed": _stats["bypassed"],
            "writes": _stats["writes"],
            "saved_usd": round(_stats["saved_usd"], 6),
            "entries": len(_entries),
        }
