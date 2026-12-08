"""Веб-рівень застосунку: сторінка пошуку і JSON-ендпоінти.

Цей файл не знає ані якою моделлю отримано вектори, ані як влаштований
індекс, ані як ранжує пошук за словами. Тут вирішується інше: що
приймаємо від сторінки, що віддаємо і з яким HTTP-статусом.

Статуси:
* 400 — запит некоректний за змістом: порожній запит, невідомий режим,
  фільтр за неіснуючим полем, спроба дістати внутрішній документ;
* 422 — тип або межі поля (наприклад, top_k поза 1–50) — перевіряє
  FastAPI через Pydantic;
* 503 — сервіс не готовий: індекс не збудовано, модель не завантажилася
  або індекс збудовано іншою моделлю;
* 500 — несподівана помилка, яку не очікуємо (не маскуємо її).

Публічний пошук показує лише `audience: клієнти` і лише `status: чинний`
(архів — за прапорцем). Внутрішні документи не потрапляють у видачу
взагалі, навіть якщо клієнт про них питає.

Індекс будується заздалегідь командою `python ingest.py` (з папки pr5),
а тут лише читається при старті.

Запуск із папки pr5:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import embeddings, index, keyword

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Старт: прочитати індекс один раз. Замість застарілого on_event."""
    load_indexes()
    yield


app = FastAPI(title="Пошук у базі знань — ПР5", lifespan=lifespan)

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
PUBLIC_AUDIENCE = "клієнти"
ACTIVE_STATUS = "чинний"
MODES = ("semantic", "keyword", "both")


class SearchRequest(BaseModel):
    """Те, що надсилає сторінка.

    `mode` — `semantic`, `keyword` або `both`. `filters` — умови на
    метадані, наприклад `{"category": "інструкція"}`; порожні значення
    ігноруються. `threshold` — поріг косинусної схожості; `None` — із
    конфігурації. `include_archive` — показувати архівні документи.
    """

    query: str = Field(default="", max_length=500)
    mode: str = "both"
    top_k: int = Field(default=index.DEFAULT_TOP_K, ge=1, le=50)
    filters: dict[str, str] = Field(default_factory=dict)
    threshold: float | None = Field(default=None, ge=-1, le=1)
    include_archive: bool = False


def hit_to_dict(hit: index.Hit) -> dict:
    """Перетворити влучення на те, що піде на сторінку."""
    return {
        "score": hit.score,
        "text": hit.chunk.text,
        "source": hit.chunk.source,
        "metadata": hit.chunk.metadata,
    }


def load_indexes() -> None:
    """Прочитати збудований індекс і зібрати BM25 з тих самих фрагментів.

    Якщо індексу немає, застосунок усе одно стартує: сторінка відкриється
    і скаже, що робити. Причину зберігаємо, щоб повернути її в 503.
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


def _require_index() -> index.SearchIndex:
    idx = app.state.index
    if idx is None:
        raise HTTPException(
            status_code=503,
            detail=app.state.load_error or "Індекс не збудовано: виконайте python ingest.py",
        )
    return idx


def _check_model(idx: index.SearchIndex) -> None:
    """Вектори індексу мають бути від тієї самої моделі, що в `.env`.

    Інакше косинус між вектором запиту й фрагментів ні про що не говорить,
    а видача виглядає правдоподібно. Краще відмовити, ніж мовчки помилитися.
    """
    if idx.model_name != embeddings.MODEL_NAME:
        raise HTTPException(
            status_code=503,
            detail=(f"Індекс збудовано моделлю {idx.model_name}, а застосунок "
                    f"налаштовано на {embeddings.MODEL_NAME}. Перебудуйте індекс: "
                    "python ingest.py"),
        )


def _public_filters(payload: SearchRequest) -> dict:
    """Фільтри, з якими йде пошук: очищені, з обов'язковою аудиторією і
    статусом. Суперечність із публічними правилами — помилка 400."""
    filters = {key: value for key, value in payload.filters.items() if value}
    audience = filters.get("audience", PUBLIC_AUDIENCE)
    if audience != PUBLIC_AUDIENCE:
        raise HTTPException(
            status_code=400,
            detail=f"Публічний пошук показує лише документи для «{PUBLIC_AUDIENCE}».",
        )
    filters["audience"] = PUBLIC_AUDIENCE
    if not payload.include_archive:
        status = filters.get("status", ACTIVE_STATUS)
        if status != ACTIVE_STATUS:
            raise HTTPException(
                status_code=400,
                detail="Архівні документи приховано: увімкніть «включати архів».",
            )
        filters["status"] = ACTIVE_STATUS
    return filters


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    """Віддати сторінку пошуку."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/status")
def api_status() -> dict:
    """Стан індексу: чи збудовано, скільки фрагментів, якою моделлю і чи
    збігається ця модель із налаштованою."""
    idx = app.state.index
    if idx is None:
        return {"ready": False,
                "hint": app.state.load_error or "індекс не збудовано — виконайте python ingest.py"}
    return {
        "ready": True,
        "chunks": len(idx),
        "documents": len({chunk.source for chunk in idx.chunks}),
        "model": idx.model_name,
        "model_matches": idx.model_name == embeddings.MODEL_NAME,
        "built_at": idx.extra.get("built_at"),
    }


@app.post("/api/search")
def api_search(payload: SearchRequest) -> dict:
    """Виконати пошук і повернути влучення обох способів.

    Відповідь: `semantic` і `keyword` (список влучень або `null`, якщо
    спосіб не запитували), `elapsed` — секунди: `embed` (кодування запиту),
    `semantic` (разом із кодуванням) і `keyword`, та `filters` — фільтри,
    з якими пройшов пошук.
    """
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Порожній запит.")
    if payload.mode not in MODES:
        raise HTTPException(status_code=400, detail=f"Невідомий режим «{payload.mode}».")

    idx = _require_index()
    filters = _public_filters(payload)
    threshold = payload.threshold if payload.threshold is not None else index.SIMILARITY_THRESHOLD
    result: dict = {"query": query, "semantic": None, "keyword": None,
                    "elapsed": {}, "filters": filters}

    try:
        if payload.mode in ("semantic", "both"):
            _check_model(idx)
            started = perf_counter()
            vector = embeddings.embed_query(query)
            result["elapsed"]["embed"] = perf_counter() - started
            hits = index.search(idx, vector, top_k=payload.top_k,
                                filters=filters, threshold=threshold)
            result["elapsed"]["semantic"] = perf_counter() - started
            result["semantic"] = [hit_to_dict(h) for h in hits]

        if payload.mode in ("keyword", "both"):
            started = perf_counter()
            hits = keyword.search(app.state.keyword_index, query,
                                  top_k=payload.top_k, filters=filters)
            result["elapsed"]["keyword"] = perf_counter() - started
            result["keyword"] = [hit_to_dict(h) for h in hits]
    except index.UnknownFilterError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except embeddings.ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except index.IndexMismatchError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return result
