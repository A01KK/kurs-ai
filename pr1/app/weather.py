"""Модуль інтеграції із зовнішнім API погоди.

Це єдине місце застосунку, яке знає про HTTP: адреси сервісів, параметри
запиту, коди відповіді й формат JSON. Веб-рівень (`app/main.py`) отримує
звідси готовий результат або зрозумілу помилку і нічого не знає про
`requests`.

Рішення, ухвалені тут:

* Параметри передаються словником (`params=`), а не склеюванням URL:
  `requests` сам екранує значення, зокрема кирилицю і пробіли в назві міста.
* Кожен запит має timeout: (час на з'єднання, час на читання). Без нього
  повільний сервер міг би тримати застосунок нескінченно довго.
* Помилки розділені за змістом, а не звалені в одну купу:
    - порожній ввід, місто не знайдено — проблема запиту користувача (4xx);
    - сервіс недоступний, таймаут, його 5xx — тимчасовий збій (503);
    - 4xx від сервісу, не той JSON, немає очікуваних полів — наш запит або
      формат відповіді не збігаються з тим, що ми очікуємо (502).
* Кожна помилка несе HTTP-статус, тож веб-рівню не треба знати, що саме
  пішло не так, — лише який статус віддати клієнтові.
"""

import logging
import math

import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# (connect, read) у секундах. Геокодування й прогноз — швидкі сервіси,
# тож 5 с на з'єднання і 10 с на читання — розумна межа для веб-запиту.
TIMEOUT = (5, 10)

logger = logging.getLogger(__name__)


class WeatherError(Exception):
    """Базова помилка отримання погоди.

    `status_code` — HTTP-статус, який отримає клієнт веб-застосунку.
    Текст винятку (`str(exc)`) — повідомлення, придатне для користувача.
    """

    status_code = 500


class InvalidCityError(WeatherError):
    """Користувач передав порожню назву міста."""

    status_code = 400


class CityNotFoundError(WeatherError):
    """Сервіс геокодування не знайшов місто з такою назвою."""

    status_code = 404


class UpstreamUnavailableError(WeatherError):
    """Зовнішній сервіс недоступний, не відповів вчасно або має збій (5xx).

    Це тимчасова проблема: користувач може спробувати ще раз.
    """

    status_code = 503


class UpstreamBadResponseError(WeatherError):
    """Зовнішній сервіс відповів, але не так, як ми очікуємо.

    Охоплює 4xx від сервісу (наш запит некоректний), тіло не у форматі JSON
    і відсутні потрібні поля. Повторний запит сам по собі не допоможе.
    """

    status_code = 502


def _get_json(url: str, params: dict) -> dict:
    """Виконати GET-запит і повернути розібране JSON-тіло.

    Вся мережева частина й розбір HTTP-відповіді — тут, в одному місці.
    """
    try:
        response = requests.get(url, params=params, timeout=TIMEOUT)
    except requests.Timeout as exc:
        logger.warning("Таймаут запиту до %s: %s", url, exc)
        raise UpstreamUnavailableError("Сервіс погоди не відповів вчасно. Спробуйте пізніше.") from exc
    except requests.ConnectionError as exc:
        logger.warning("Немає з'єднання з %s: %s", url, exc)
        raise UpstreamUnavailableError("Сервіс погоди недоступний. Спробуйте пізніше.") from exc
    except requests.RequestException as exc:
        logger.warning("Помилка запиту до %s: %s", url, exc)
        raise UpstreamUnavailableError("Не вдалося звернутися до сервісу погоди.") from exc

    if response.status_code >= 500:
        logger.warning("Сервіс %s повернув %s", url, response.status_code)
        raise UpstreamUnavailableError("Сервіс погоди тимчасово має збій. Спробуйте пізніше.")

    if response.status_code >= 400:
        # 4xx означає, що запит сформовано неправильно — це помилка інтеграції,
        # а не користувача. Причину з тіла відповіді пишемо в лог, а не в
        # повідомлення для користувача.
        logger.error("Сервіс %s відхилив запит: %s %s", url, response.status_code, response.text[:300])
        raise UpstreamBadResponseError("Сервіс погоди відхилив запит.")

    try:
        data = response.json()
    except ValueError as exc:
        logger.error("Сервіс %s повернув не JSON: %s", url, response.text[:300])
        raise UpstreamBadResponseError("Сервіс погоди повернув неочікувану відповідь.") from exc

    if not isinstance(data, dict):
        raise UpstreamBadResponseError("Сервіс погоди повернув неочікувану відповідь.")
    return data


def _as_number(value, field: str) -> float:
    """Перетворити значення поля на скінченне число або впасти з зрозумілою помилкою."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise UpstreamBadResponseError(f"Неочікуваний формат поля «{field}».") from exc
    if not math.isfinite(number):
        raise UpstreamBadResponseError(f"Неочікуваний формат поля «{field}».")
    return number


def find_city(name: str) -> dict:
    """Знайти координати міста за його назвою.

    Повертає словник з ключами `name`, `country`, `latitude`, `longitude`.
    Кидає `InvalidCityError`, якщо назву порожня, і `CityNotFoundError`,
    якщо сервіс не знайшов жодного збігу.

    Важливо: для неіснуючого міста Open-Meteo не повертає порожній список,
    а взагалі не додає ключ `results`. Тому відсутність ключа — це «не знайдено»,
    а не помилка формату.
    """
    query = (name or "").strip()
    if not query:
        raise InvalidCityError("Введіть назву міста.")

    data = _get_json(
        GEOCODING_URL,
        params={"name": query, "count": 1, "language": "uk", "format": "json"},
    )

    results = data.get("results")
    if results is None or results == []:
        raise CityNotFoundError(f"Місто «{query}» не знайдено.")
    if not isinstance(results, list) or not isinstance(results[0], dict):
        raise UpstreamBadResponseError("Сервіс геокодування повернув неочікувану відповідь.")

    place = results[0]
    try:
        latitude = _as_number(place["latitude"], "latitude")
        longitude = _as_number(place["longitude"], "longitude")
    except KeyError as exc:
        raise UpstreamBadResponseError(f"У відповіді геокодування немає поля «{exc.args[0]}».") from exc

    return {
        "name": place.get("name") or query,
        "country": place.get("country"),
        "latitude": latitude,
        "longitude": longitude,
    }


def get_current_weather(city: str) -> dict:
    """Повернути поточну погоду в місті: температуру й швидкість вітру.

    Спершу геокодування (назва → координати), потім прогноз за координатами.
    Успішний результат — словник, який веб-рівень віддає як JSON.
    """
    place = find_city(city)

    data = _get_json(
        FORECAST_URL,
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,wind_speed_10m",
        },
    )

    current = data.get("current")
    if not isinstance(current, dict):
        raise UpstreamBadResponseError("У відповіді прогнозу немає блоку «current».")

    try:
        temperature = _as_number(current["temperature_2m"], "temperature_2m")
        wind_speed = _as_number(current["wind_speed_10m"], "wind_speed_10m")
    except KeyError as exc:
        raise UpstreamBadResponseError(f"У відповіді прогнозу немає поля «{exc.args[0]}».") from exc

    units = data.get("current_units") or {}

    return {
        "city": place["name"],
        "country": place["country"],
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "time": current.get("time"),
        "temperature": temperature,
        "temperature_unit": units.get("temperature_2m", "°C"),
        "wind_speed": wind_speed,
        "wind_speed_unit": units.get("wind_speed_10m", "km/h"),
    }
