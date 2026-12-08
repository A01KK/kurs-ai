"""Веб-рівень застосунку: сторінка зі зверненням і JSON-ендпоінт.

Цей файл не має знати ані про провайдера моделі, ані про те, як
складається запит до неї, — усе це лишається в `app/llm.py`. Тут
вирішується інше: що застосунок віддає клієнтові та з яким HTTP-статусом.

Запуск із папки pr3:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from . import llm

logger = logging.getLogger(__name__)

app = FastAPI(title="Помічник служби підтримки — ПР3")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
CONTEXT_FILE = Path(__file__).parent.parent / "context.md"


class Question(BaseModel):
    """Звернення користувача."""

    question: str = ""  # порожнє — не помилка валідації, а зрозуміле повідомлення від llm.ask


def load_context() -> str:
    """Прочитати правила організації, на підставі яких відповідає модель.

    Контекст — це дані застосунку, а не знання моделі. Він живе окремим
    файлом і читається при кожному запиті: замінили `context.md` — наступна
    відповідь уже спирається на нові правила, без перезапуску.
    """
    return CONTEXT_FILE.read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Віддати сторінку зі зверненням."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.post("/api/ask")
def api_ask(payload: Question):
    """Повернути відповідь помічника у форматі JSON.

    Успіх — 200 з відповіддю, назвою моделі й часом виконання. Помилка —
    HTTP-статус, який визначає модуль `llm`:
      * 400 — порожнє або надто довге звернення;
      * 429 — ліміт запитів провайдера, після повторів;
      * 502 — сервіс відхилив запит або віддав порожню відповідь;
      * 503 — сервіс тимчасово недоступний, після повторів;
      * 504 — модель не відповіла за LLM_TIMEOUT секунд;
      * 500 — не налаштовано доступ або ключ відхилено (потрібна дія адміністратора).
    Тіло помилки — `{"detail": "..."}` зі зрозумілим текстом. Технічні деталі
    провайдера пишуться в журнал, а не показуються користувачеві.
    """
    try:
        context = load_context()
    except OSError:
        logger.exception("Не вдалося прочитати context.md")
        return JSONResponse(
            status_code=500,
            content={"detail": "Правила магазину тимчасово недоступні."},
        )

    try:
        return llm.ask(payload.question, context)
    except llm.LLMError as exc:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})
