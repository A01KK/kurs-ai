"""Веб-рівень застосунку: сторінка розбору рахунків і JSON-ендпоінти.

Цей файл не знає ані як готується зображення, ані якою моделлю й за
якою інструкцією вилучено поля, ані якими правилами їх перевірено — усе
це в `app/images.py`, `app/llm.py`, `app/schema.py`, `app/rules.py` і
поєднується в `app/extraction.py`. Тут вирішується інше: що застосунок
приймає від сторінки, що віддає їй і з яким HTTP-статусом.

Запуск із папки pr7:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from . import extraction, images, llm

app = FastAPI(title="Розбір рахунків — ПР7")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}

# Зразки віддаються як статичні файли, щоб сторінка могла їх показати й
# надіслати на розбір так само, як завантажений користувачем файл.
app.mount("/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")


# Статуси HTTP за видом помилки: файл — 4xx, збій моделі — за її природою.
IMAGE_STATUS = {
    "empty": 400,
    "too_large": 413,
    "too_many_pixels": 413,
    "not_image": 415,
    "too_small": 422,
    "too_blurred": 422,
}
LLM_STATUS = {
    "config": 503,
    "auth": 503,
    "timeout": 504,
    "rate_limit": 429,
    "unavailable": 503,
    "bad_response": 502,
    "truncated": 502,
}


def result_to_dict(result: extraction.Result) -> dict:
    """Перетворити результат конвеєра на те, що піде на сторінку."""
    return {
        "decision": result.decision,
        "reasons": result.reasons,
        "document": result.document,
        "issues": [asdict(issue) for issue in result.issues],
        "image": result.image,
        "model": result.model,
        "elapsed": result.elapsed,
        "usage": result.usage,
    }


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    """Віддати сторінку."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/samples")
def api_samples() -> dict:
    """Перелік зразків за папками: `clean`, `degraded` і, якщо є, `own`."""
    groups = {}
    for folder in sorted(p for p in SAMPLES_DIR.iterdir() if p.is_dir()):
        files = sorted(f.name for f in folder.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
        if files:
            groups[folder.name] = files
    return groups


@app.post("/api/extract")
async def api_extract(image: UploadFile = File(...)) -> dict:
    """Розібрати документ і повернути поля, проблеми й рішення.

    Файл читається не більше ніж `UPLOAD_MAX_BYTES + 1` байтів: завеликий
    файл не вичитується цілком. Непридатний файл — 400/413/415/422 з
    поясненням; збій моделі — за `LLM_STATUS`. Інші збої — 500.
    """
    content = await image.read(images.UPLOAD_MAX_BYTES + 1)
    try:
        result = extraction.process(content)
    except images.ImageError as exc:
        raise HTTPException(status_code=IMAGE_STATUS.get(exc.kind, 422), detail=str(exc)) from exc
    except llm.LLMError as exc:
        raise HTTPException(status_code=LLM_STATUS.get(exc.kind, 503), detail=str(exc)) from exc
    return result_to_dict(result)
