"""Веб-рівень застосунку: сторінка помічника і JSON-ендпоінти.

Цей файл не знає ані як шукаються фрагменти, ані як збирається контекст,
ані якою моделлю й за якою інструкцією отримано відповідь — усе це
лишається в `app/retrieval.py`, `app/llm.py`, `app/schema.py` і
поєднується в `app/rag.py`. Тут вирішується інше: що застосунок приймає
від сторінки, що віддає їй і з яким HTTP-статусом.

Індекс будується заздалегідь командою `python ingest.py` (з папки pr6),
а тут лише читається при старті — як у ПР5.

Запуск із папки pr6:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import embeddings, index, keyword, llm, rag, retrieval

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Старт: прочитати індекс один раз. Замість застарілого on_event."""
    load_indexes()
    yield


app = FastAPI(title="Помічник за базою знань — ПР6", lifespan=lifespan)

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


class AskRequest(BaseModel):
    """Те, що надсилає сторінка.

    `filters` — умови на метадані, які обрав користувач, наприклад
    `{"product": "Вега S"}`; порожній словник — без фільтрів. Те, що
    користувач обирати не має (аудиторія документа), сюди не входить —
    це рішення коду, а не сторінки.
    """

    question: str = Field(default="", max_length=1000)
    filters: dict[str, str] = Field(default_factory=dict)


def hit_to_dict(hit: index.Hit) -> dict:
    return {
        "score": hit.score,
        "text": hit.chunk.text,
        "source": hit.chunk.source,
        "metadata": hit.chunk.metadata,
    }


def answer_to_dict(result: rag.Answer) -> dict:
    """Перетворити результат конвеєра на те, що піде на сторінку."""
    return {
        "answer": result.text,
        "found": result.found,
        "sources": [
            {"ref": s.ref, "score": s.score, "source": s.chunk.source,
             "metadata": s.chunk.metadata, "text": s.chunk.text}
            for s in result.sources
        ],
        "retrieved": [hit_to_dict(h) for h in result.retrieved],
        "model": result.model,
        "elapsed": result.elapsed,
        "usage": result.usage,
        "warnings": result.warnings,
        "raw_text": result.raw_text,
    }


# Статус HTTP за видом помилки моделі. Таймаут — 504, ліміт — 429,
# відповідь, яку не вдалося перевірити, — 502, решта збоїв — 503.
LLM_STATUS = {
    "config": 503,
    "auth": 503,
    "timeout": 504,
    "rate_limit": 429,
    "unavailable": 503,
    "bad_response": 502,
}


def load_indexes() -> None:
    """Прочитати збудований індекс і зібрати індекс за словами з тих
    самих фрагментів — як у ПР5.

    Без індексу застосунок усе одно стартує: сторінка має відкритися й
    пояснити, що робити.
    """
    app.state.index = None
    app.state.keyword_index = None
    app.state.load_error = None
    try:
        app.state.index = index.load()
    except Exception as exc:  # noqa: BLE001 — старт не має падати без індексу
        app.state.load_error = str(exc)
        print(f"Індекс не завантажено: {type(exc).__name__}: {exc}")
        return
    app.state.keyword_index = keyword.build(app.state.index.chunks)


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    """Віддати сторінку помічника."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/status")
def api_status() -> dict:
    """Стан індексу: чи збудовано, скільки фрагментів, якою моделлю."""
    idx = app.state.index
    if idx is None:
        return {"ready": False, "hint": "індекс не збудовано — виконайте python ingest.py"}
    sources = {chunk.source for chunk in idx.chunks}
    return {
        "ready": True,
        "chunks": len(idx),
        "documents": len(sources),
        "model": idx.model_name,
    }


@app.post("/api/ask")
def api_ask(payload: AskRequest) -> dict:
    """Відповісти на питання й повернути відповідь із джерелами.

    Порожнє питання — 400. Без індексу — 503 із поясненням. Фільтр, якого
    немає, або запит на внутрішні чи архівні документи — 400. Збої моделі —
    за `LLM_STATUS`. Невідомі збої не маскуються: вони дають 500.
    """
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Напишіть ваше питання.")
    if app.state.index is None:
        raise HTTPException(
            status_code=503,
            detail=app.state.load_error or "Індекс не збудовано: виконайте python ingest.py",
        )
    filters = {key: value for key, value in payload.filters.items() if value}
    try:
        result = rag.answer(
            question,
            app.state.index,
            app.state.keyword_index,
            filters=filters or None,
        )
    except (retrieval.ForbiddenFilterError, index.UnknownFilterError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (embeddings.ModelUnavailableError, index.IndexMismatchError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except llm.LLMError as exc:
        raise HTTPException(status_code=LLM_STATUS.get(exc.kind, 503), detail=str(exc)) from exc
    return answer_to_dict(result)
