"""Обмеження частоти звертань до власного API.

Алгоритм — ковзне вікно з журналом часів (`deque`). Вибір, а не кошик
жетонів: для 10 запитів на хвилину журнал займає кілька рядків і дає
точний `Retry-After` — це момент, коли випаде найстаріший запит і звільниться
місце. Кошик жетонів дав би пружність для сплесків, яких тут не треба.

Відмовлені запити теж зараховуються: їх приймають і з ними щось робиться
(чернетка стартує), а клієнт, що безперервно натискає, не має вигоди від
того, що відмови «не рахуються».

Ключ клієнта — рядок `client` із тіла запиту. У справжньому застосунку
його взяв би веб-рівень із сесії, а не сторінка.

Межа: журнал у памʼяті, скидається з перезапуском; клієнтів без
активності не прибираємо — для курсу досить.
"""

import math
import os
import threading
import time
from collections import deque

WINDOW = 60.0

_lock = threading.Lock()
_hits: dict[str, deque] = {}


class RateLimited(Exception):
    """Ліміт вичерпано. `retry_after` — через скільки секунд пробувати."""

    def __init__(self, retry_after: float) -> None:
        super().__init__(f"ліміт вичерпано, повторіть через {retry_after:.0f} с")
        self.retry_after = retry_after


def _per_minute() -> int:
    return int(os.getenv("RATE_LIMIT_PER_MINUTE", "10"))


def settings() -> dict:
    """Чинні обмеження — для сторінки."""
    return {"per_minute": _per_minute()}


def acquire(client: str) -> None:
    """Зарахувати одне звертання клієнта або підняти `RateLimited`."""
    limit = _per_minute()
    now = time.monotonic()
    with _lock:
        hits = _hits.setdefault(client, deque())
        while hits and now - hits[0] >= WINDOW:
            hits.popleft()
        if len(hits) >= limit:
            wait = WINDOW - (now - hits[0])
            raise RateLimited(float(max(1, math.ceil(wait))))
        hits.append(now)
