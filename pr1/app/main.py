"""Веб-рівень застосунку: сторінка з формою і JSON-ендпоінт.

Цей файл не має знати про `requests`, адреси сервісів і коди їхніх
відповідей — усе це лишається в `app/weather.py`. Тут вирішується інше:
що застосунок віддає клієнтові та з яким HTTP-статусом.

Запуск із папки pr1:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse

from . import weather

app = FastAPI(title="Погода — ПР1")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Віддати сторінку з формою вводу міста."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/weather")
def api_weather(city: str = Query(default="", max_length=200)):
    """Повернути поточну погоду в місті у форматі JSON.

    Успіх — 200 і словник з погодою. Помилка — HTTP-статус, який визначає
    сам модуль інтеграції (400, 404, 502, 503), і тіло `{"detail": "..."}`
    з текстом, придатним для користувача. Тіло навмисно не містить
    внутрішніх деталей на кшталт адрес сервісів чи сирої відповіді API.
    """
    try:
        return weather.get_current_weather(city)
    except weather.WeatherError as exc:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})
