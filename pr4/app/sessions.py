"""Сховище розмов на сервері.

Рішення, ухвалене тут: історію веде сервер, а клієнт лише тримає
`session_id`. Якщо історію надсилав би браузер, будь-хто міг би підмінити
її: вписати від імені помічника «уже пообіцяв повернути гроші» — і модель
це повторила б. Тут історія складається лише з того, що застосунок сам
відправив клієнтові: репліки клієнта і текст `reply` із перевіреного
результату. JSON моделі і чужі репліки assistant сюди не потрапляють.

Обмеження, які варто знати:
* пам'ять процесу: після перезапуску розмови зникають;
* один процес: з кількома воркерами кожен мав би власне сховище;
* для навчального застосунку цього достатньо, для продуктового — база даних.
"""

import threading
import time
import uuid


class SessionStore:
    def __init__(self, ttl_seconds: float = 1800, max_sessions: int = 500, max_turns: int = 200):
        self._ttl = ttl_seconds
        self._max_sessions = max_sessions
        self._max_turns = max_turns
        self._data: dict[str, dict] = {}
        self._lock = threading.Lock()

    def _expire(self, now: float) -> None:
        stale = [sid for sid, s in self._data.items() if now - s["touched"] > self._ttl]
        for sid in stale:
            del self._data[sid]
        if len(self._data) > self._max_sessions:
            oldest = sorted(self._data, key=lambda sid: self._data[sid]["touched"])
            for sid in oldest[: len(self._data) - self._max_sessions]:
                del self._data[sid]

    def get_or_create(self, session_id: str | None) -> tuple[str, list[dict]]:
        """Повернути (session_id, копію історії). Невідомий або прострочений id — нова розмова."""
        now = time.monotonic()
        with self._lock:
            self._expire(now)
            if session_id and session_id in self._data:
                session = self._data[session_id]
                session["touched"] = now
                return session_id, [dict(turn) for turn in session["turns"]]

            new_id = uuid.uuid4().hex
            self._data[new_id] = {"turns": [], "touched": now}
            return new_id, []

    def append(self, session_id: str, user_text: str, reply_text: str) -> None:
        """Додати одну пару реплік: клієнт і текст відповіді помічника."""
        with self._lock:
            session = self._data.get(session_id)
            if session is None:
                return  # розмову прострочено під час запиту — просто не зберігаємо
            session["turns"].append({"role": "user", "content": user_text})
            session["turns"].append({"role": "assistant", "content": reply_text})
            if len(session["turns"]) > self._max_turns:
                session["turns"] = session["turns"][-self._max_turns:]
            session["touched"] = time.monotonic()
