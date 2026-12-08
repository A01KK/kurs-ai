"""Тести модуля інтеграції ПР1. Мережі не потребують.

Запуск із папки pr1:

    python -m unittest discover -s tests -v

Успішні сценарії читають реальні зразки з `samples/`. Збої імітуються через
підміну `requests.get`, щоб відтворити таймаут, недоступність, 4xx, 5xx і
некоректне тіло без звернення до сервісу.
"""

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import requests

PR1 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PR1))

from app import weather  # noqa: E402

SAMPLES = PR1 / "samples"


def load_sample(name: str) -> dict:
    return json.loads((SAMPLES / name).read_text(encoding="utf-8"))


class FakeResponse:
    def __init__(self, status_code=200, json_data=None, text=None):
        self.status_code = status_code
        self._json = json_data
        self.text = text if text is not None else json.dumps(json_data)

    def json(self):
        if self._json is None:
            raise ValueError("not JSON")
        return self._json


def route(geocoding=None, forecast=None):
    """Повернути підміну requests.get, яка відповідає залежно від URL."""

    def fake_get(url, params=None, timeout=None):
        if url == weather.GEOCODING_URL:
            result = geocoding
        else:
            result = forecast
        if isinstance(result, Exception):
            raise result
        return result

    return fake_get


class FindCityTests(unittest.TestCase):
    def test_found_returns_coordinates(self):
        geo = FakeResponse(200, load_sample("geocoding-kyiv.json"))
        with mock.patch("app.weather.requests.get", side_effect=route(geocoding=geo)):
            place = weather.find_city("Київ")
        self.assertEqual(place["name"], "Київ")
        self.assertEqual(place["country"], "Україна")
        self.assertAlmostEqual(place["latitude"], 50.45466)
        self.assertAlmostEqual(place["longitude"], 30.5238)

    def test_missing_results_key_means_not_found(self):
        # Реальна відповідь: для неіснуючого міста ключа results немає взагалі.
        geo = FakeResponse(200, load_sample("geocoding-not-found.json"))
        with mock.patch("app.weather.requests.get", side_effect=route(geocoding=geo)):
            with self.assertRaises(weather.CityNotFoundError) as ctx:
                weather.find_city("Неіснуюче місто")
        self.assertEqual(ctx.exception.status_code, 404)

    def test_empty_results_list_means_not_found(self):
        geo = FakeResponse(200, {"results": []})
        with mock.patch("app.weather.requests.get", side_effect=route(geocoding=geo)):
            with self.assertRaises(weather.CityNotFoundError):
                weather.find_city("Ххх")

    def test_empty_name_is_rejected_without_network(self):
        with mock.patch("app.weather.requests.get") as get:
            for value in ("", "   ", None):
                with self.assertRaises(weather.InvalidCityError) as ctx:
                    weather.find_city(value)
                self.assertEqual(ctx.exception.status_code, 400)
            get.assert_not_called()

    def test_name_is_passed_as_params_not_in_url(self):
        geo = FakeResponse(200, load_sample("geocoding-kyiv.json"))
        with mock.patch("app.weather.requests.get", side_effect=route(geocoding=geo)) as get:
            weather.find_city("  Київ  ")
        args, kwargs = get.call_args
        self.assertEqual(args[0], weather.GEOCODING_URL)
        self.assertEqual(kwargs["params"]["name"], "Київ")
        self.assertIn("timeout", kwargs)
        self.assertNotIn("?", args[0])

    def test_place_without_coordinates_is_bad_response(self):
        geo = FakeResponse(200, {"results": [{"name": "Київ"}]})
        with mock.patch("app.weather.requests.get", side_effect=route(geocoding=geo)):
            with self.assertRaises(weather.UpstreamBadResponseError):
                weather.find_city("Київ")


class GetCurrentWeatherTests(unittest.TestCase):
    def test_success_with_real_samples(self):
        geo = FakeResponse(200, load_sample("geocoding-kyiv.json"))
        fc = FakeResponse(200, load_sample("forecast-kyiv.json"))
        with mock.patch("app.weather.requests.get", side_effect=route(geo, fc)):
            data = weather.get_current_weather("Київ")
        self.assertEqual(data["city"], "Київ")
        self.assertEqual(data["temperature"], 23.6)
        self.assertEqual(data["temperature_unit"], "°C")
        self.assertEqual(data["wind_speed"], 5.2)
        self.assertEqual(data["wind_speed_unit"], "km/h")
        self.assertEqual(data["time"], "2026-08-31T19:45")

    def test_forecast_request_uses_geocoded_coordinates(self):
        geo = FakeResponse(200, load_sample("geocoding-kyiv.json"))
        fc = FakeResponse(200, load_sample("forecast-kyiv.json"))
        with mock.patch("app.weather.requests.get", side_effect=route(geo, fc)) as get:
            weather.get_current_weather("Київ")
        forecast_call = get.call_args_list[1]
        self.assertEqual(forecast_call.args[0], weather.FORECAST_URL)
        self.assertAlmostEqual(forecast_call.kwargs["params"]["latitude"], 50.45466)
        self.assertEqual(forecast_call.kwargs["params"]["current"], "temperature_2m,wind_speed_10m")

    def test_city_not_found_stops_before_forecast(self):
        geo = FakeResponse(200, load_sample("geocoding-not-found.json"))
        with mock.patch("app.weather.requests.get", side_effect=route(geo)) as get:
            with self.assertRaises(weather.CityNotFoundError):
                weather.get_current_weather("Ххх")
        self.assertEqual(get.call_count, 1)

    def test_missing_current_block_is_bad_response(self):
        geo = FakeResponse(200, load_sample("geocoding-kyiv.json"))
        fc = FakeResponse(200, {"latitude": 50.4, "longitude": 30.5})
        with mock.patch("app.weather.requests.get", side_effect=route(geo, fc)):
            with self.assertRaises(weather.UpstreamBadResponseError):
                weather.get_current_weather("Київ")

    def test_missing_field_is_bad_response(self):
        geo = FakeResponse(200, load_sample("geocoding-kyiv.json"))
        fc = FakeResponse(200, {"current": {"temperature_2m": 10.0}})
        with mock.patch("app.weather.requests.get", side_effect=route(geo, fc)):
            with self.assertRaises(weather.UpstreamBadResponseError):
                weather.get_current_weather("Київ")

    def test_non_numeric_value_is_bad_response(self):
        geo = FakeResponse(200, load_sample("geocoding-kyiv.json"))
        fc = FakeResponse(200, {"current": {"temperature_2m": "тепло", "wind_speed_10m": 3}})
        with mock.patch("app.weather.requests.get", side_effect=route(geo, fc)):
            with self.assertRaises(weather.UpstreamBadResponseError):
                weather.get_current_weather("Київ")


class TransportFailureTests(unittest.TestCase):
    """Збої мережі й HTTP-статусів: усе має перетворюватися на WeatherError."""

    def assert_fails_with(self, exc_type, status, **responses):
        with mock.patch("app.weather.requests.get", side_effect=route(**responses)):
            with self.assertRaises(exc_type) as ctx:
                weather.get_current_weather("Київ")
        self.assertEqual(ctx.exception.status_code, status)
        return str(ctx.exception)

    def test_timeout_is_503(self):
        self.assert_fails_with(
            weather.UpstreamUnavailableError, 503,
            geocoding=requests.Timeout("slow"),
        )

    def test_connection_error_is_503(self):
        self.assert_fails_with(
            weather.UpstreamUnavailableError, 503,
            geocoding=requests.ConnectionError("no route"),
        )

    def test_forecast_timeout_is_503(self):
        geo = FakeResponse(200, load_sample("geocoding-kyiv.json"))
        self.assert_fails_with(
            weather.UpstreamUnavailableError, 503,
            geocoding=geo, forecast=requests.Timeout("slow"),
        )

    def test_upstream_5xx_is_503(self):
        self.assert_fails_with(
            weather.UpstreamUnavailableError, 503,
            geocoding=FakeResponse(503, None, text="down"),
        )

    def test_upstream_4xx_is_502_and_message_hides_details(self):
        # Реальна відповідь 400 із полем reason: у повідомленні для користувача
        # його бути не має, але сам статус і текст сервісу — у лозі.
        geo = FakeResponse(200, load_sample("geocoding-kyiv.json"))
        message = self.assert_fails_with(
            weather.UpstreamBadResponseError, 502,
            geocoding=geo,
            forecast=FakeResponse(400, load_sample("forecast-error-400.json")),
        )
        self.assertNotIn("latitude", message)
        self.assertNotIn("Parameter", message)

    def test_non_json_body_is_502(self):
        self.assert_fails_with(
            weather.UpstreamBadResponseError, 502,
            geocoding=FakeResponse(200, None, text="<html>proxy</html>"),
        )

    def test_json_list_instead_of_object_is_502(self):
        self.assert_fails_with(
            weather.UpstreamBadResponseError, 502,
            geocoding=FakeResponse(200, [1, 2, 3]),
        )

    def test_unexpected_request_exception_is_503(self):
        self.assert_fails_with(
            weather.UpstreamUnavailableError, 503,
            geocoding=requests.RequestException("weird"),
        )


if __name__ == "__main__":
    unittest.main()
