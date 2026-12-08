"""Веб-рівень застосунку: сторінка із завантаженням файлу і JSON-ендпоінт.

Цей файл не має знати про `ultralytics`, ваги моделі й формат її «сирого»
виводу — усе це лишається в `app/detector.py`. Тут вирішується інше: що
застосунок віддає клієнтові та з яким HTTP-статусом.

Запуск із папки pr2:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from . import detector

logger = logging.getLogger(__name__)

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"

# Обмеження розміру файлу. Без нього можна надіслати гігабайти й забити
# пам'ять сервера ще до того, як модель щось спробує зробити.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Завантажити модель один раз при старті, до першого запиту.

    Якщо ваги не завантажилися, застосунок усе одно стартує: сторінка
    працює, а `/api/detect` повертатиме 503 і спробує завантажити модель
    знову при наступному запиті.
    """
    try:
        detector.load_model()
    except detector.DetectionError:
        logger.warning("Модель не завантажилася при старті; спроба повториться при запиті.")
    yield


app = FastAPI(title="Детекція обʼєктів — ПР2", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Віддати сторінку із завантаженням зображення."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.post("/api/detect")
async def api_detect(
    image: UploadFile = File(...),
    confidence: float = Query(
        default=detector.DEFAULT_CONFIDENCE,
        ge=0.0,
        le=1.0,
        description="Поріг упевненості: передбачення нижче за нього відкидаються.",
    ),
):
    """Повернути знайдені на зображенні обʼєкти у форматі JSON.

    Успіх — 200 і результат детекції. Помилка — HTTP-статус:
      * 400 — порожній файл, не зображення, пошкоджений файл;
      * 413 — файл більший за MAX_UPLOAD_BYTES;
      * 422 — поріг поза межами 0..1 або файл не передано (перевірка FastAPI);
      * 500 — збій під час передбачення;
      * 503 — модель не завантажилася.
    У всіх випадках помилки тіло має вигляд `{"detail": "..."}`.
    """
    content = await image.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        return JSONResponse(
            status_code=413,
            content={"detail": "Файл завеликий. Максимум 10 МБ."},
        )

    try:
        return detector.detect(content, confidence=confidence)
    except detector.DetectionError as exc:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})
