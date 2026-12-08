"""Веб-рівень застосунку: сторінка діалогу і JSON-ендпоінт.

Цей файл не має знати ані про провайдера моделі, ані про те, як
складається запит, ані про те, як виглядає схема відповіді, — усе це
лишається в `app/llm.py` і `app/schema.py`. Історію розмови веде
`app/sessions.py`. Тут вирішується інше: що застосунок приймає від
сторінки, що віддає їй і з яким HTTP-статусом.

Запуск із папки pr4:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from . import llm
from .sessions import SessionStore

logger = logging.getLogger(__name__)

app = FastAPI(title="Помічник служби підтримки — ПР4")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
CONTEXT_FILE = Path(__file__).parent.parent / "context.md"

sessions = SessionStore()


class ChatRequest(BaseModel):
    """Нове повідомлення клієнта і, якщо є, ідентифікатор розмови.

    Історії в запиті немає навмисно: її веде сервер. Клієнт не може
    вписати від імені помічника репліку, якої не було.
    """

    message: str = ""
    session_id: str | None = None


def load_context() -> str:
    """Прочитати правила магазину. Читається при кожному запиті, тож заміна
    `context.md` змінює відповіді без перезапуску."""
    return CONTEXT_FILE.read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Віддати сторінку діалогу."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.post("/api/chat")
def api_chat(payload: ChatRequest):
    """Повернути структуровану відповідь помічника у форматі JSON.

    Успіх — 200: `session_id`, `result` (перевірена відповідь; текст для
    клієнта — `result.reply`; поля `escalate`, `topic` тощо), `model`,
    `elapsed`, `usage`, `attempts`, `fallback`, `warnings` та інші службові
    поля. Помилка — `{"detail": "..."}` з таким статусом:
      * 400 — порожнє або надто довге звернення;
      * 413 — звернення не вміщується в бюджет токенів;
      * 429 — ліміт запитів провайдера після повторів;
      * 502 — сервіс відхилив запит;
      * 503 — сервіс тимчасово недоступний після повторів;
      * 504 — модель не відповіла вчасно;
      * 500 — не налаштовано доступ або ключ відхилено.
    Відповідь, яка не пройшла перевірку за схемою, не доходить до клієнта:
    модель має один повтор, а якщо й він не дав результату, клієнт отримує
    безпечну відповідь із `fallback = true` і `escalate = true`.
    """
    session_id, history = sessions.get_or_create(payload.session_id)

    try:
        context = load_context()
    except OSError:
        logger.exception("Не вдалося прочитати context.md")
        return JSONResponse(status_code=500, content={"detail": "Правила магазину тимчасово недоступні."})

    try:
        outcome = llm.ask(payload.message, history, context, mode="context")
    except llm.LLMError as exc:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    sessions.append(session_id, payload.message.strip(), outcome["result"]["reply"])
    return {"session_id": session_id, **outcome}
