"""Справжній провайдер: OpenAI-сумісний API — той самий, що в ПР3–ПР9.

Єдиний модуль застосунку, який імпортує SDK `openai`. SDK імпортується
всередині методів, а не на початку файлу: застосунок у режимі `mock`
запускається й тестується без пакета `openai`.

Рішення:

* `max_retries=0`. Повторює шлюз — бо тільки він бачить спроби, бюджет
  часу й запасний варіант і може записати їх у журнал. Якби повторював
  SDK, одна «спроба» шлюзу мовчки перетворилася б на кілька звернень, і
  таймаути з бюджетом перестали б відповідати дійсності.
* таймаути httpx: `connect` і `write` — `LLM_TIMEOUT`; `read` —
  `LLM_IDLE_TIMEOUT`. У streaming `read` — це час між байтами, тобто
  саме таймаут бездіяльності. Шлюз додатково рахує фрагменти сам, бо SDK
  не знає про «перший фрагмент» і про весь запит.
* збої зводимо до `ProviderError` за видом. `APITimeoutError` перевіряємо
  раніше за `APIConnectionError`, бо він є його підкласом.
* `retry_after` беремо із заголовка `Retry-After` (секунди). Формат
  HTTP-date не розбираємо — тоді повтор рахує шлюз сам.
* `stream_options={"include_usage": True}` просимо, щоб останній фрагмент
  мав токени. Деякі провайдери цього параметра не приймають — тоді
  `LLM_STREAM_USAGE=0`, і `usage` буде `None` (так і записуємо в журнал).
* у `detail` (журнал) — тип винятку і текст без ключа. Ключ і текст
  запиту ні в `detail`, ні в `message` не потрапляють.
* закриття потоку: якщо споживач перестав читати, генератор закриває
  `stream` — токени, яких ми не дочитали, не оплачуються.
"""

import os
from typing import Iterator

from .base import Chunk, ProviderError, Request, Result


def _retry_after(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None  # HTTP-date не розбираємо; паузу рахує шлюз


def _usage(u) -> dict | None:
    """usage SDK → наш dict; кешовані провайдером вхідні — якщо віддано."""
    if not u:
        return None
    details = getattr(u, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) if details is not None else 0
    return {"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens,
            "total_tokens": u.total_tokens, "cached_tokens": cached or 0}


def _map_error(exc: Exception, api_key: str) -> ProviderError:
    """Звести виняток SDK до `ProviderError`. Порядок перевірок важливий."""
    import openai  # локально: див. докстрінг модуля

    text = f"{type(exc).__name__}: {exc}"
    if api_key:
        text = text.replace(api_key, "***")

    if isinstance(exc, openai.APITimeoutError):
        return ProviderError("timeout", "Провайдер не відповів вчасно.",
                             retryable=True, detail=text)
    if isinstance(exc, openai.RateLimitError):
        return ProviderError("rate_limit", "Провайдер тимчасово обмежив запити.",
                             retryable=True, retry_after=_retry_after(exc), detail=text)
    if isinstance(exc, openai.APIConnectionError):
        return ProviderError("unavailable", "Немає зʼєднання з провайдером.",
                             retryable=True, detail=text)
    if isinstance(exc, openai.InternalServerError):
        return ProviderError("unavailable", "Провайдер тимчасово недоступний.",
                             retryable=True, retry_after=_retry_after(exc), detail=text)
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return ProviderError("auth", "Ключ доступу до моделі відхилено. Повідомте адміністратора.",
                             retryable=False, detail=text)
    if isinstance(exc, (openai.BadRequestError, openai.NotFoundError)):
        return ProviderError("bad_request", "Провайдер не прийняв запит (перевірте назву моделі).",
                             retryable=False, detail=text)
    if isinstance(exc, openai.APIStatusError):
        code = getattr(exc, "status_code", 0)
        retry = code in (408, 409, 425)
        return ProviderError("unavailable" if retry else "unknown",
                             "Провайдер повернув помилку.", retryable=retry, detail=text)
    return ProviderError("unknown", "Невідома помилка звернення до моделі.",
                         retryable=False, detail=text)


class OpenAICompatProvider:
    """Провайдер поверх OpenAI-сумісного API."""

    name = "openai"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float,
                 idle_timeout: float | None = None) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.idle_timeout = idle_timeout if idle_timeout is not None else timeout
        self._client = None

    def _get_client(self):
        if not self.api_key:
            raise ProviderError("auth", "Ключ доступу до моделі не налаштовано.",
                                retryable=False, detail="LLM_API_KEY порожній")
        if self._client is None:
            try:
                import httpx
                import openai
            except ImportError as exc:
                raise ProviderError("unknown", "Не встановлено пакет для звернень до моделі.",
                                    retryable=False, detail=f"ImportError: {exc}") from exc
            self._client = openai.OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                max_retries=0,  # повторює шлюз — див. докстрінг
                timeout=httpx.Timeout(self.timeout, read=self.idle_timeout),
            )
        return self._client

    def _params(self, request: Request) -> dict:
        return {
            "model": request.model or self.model,
            "messages": request.messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }

    def complete(self, request: Request) -> Result:
        """Отримати відповідь цілком (без streaming)."""
        client = self._get_client()
        params = self._params(request)
        try:
            resp = client.chat.completions.create(**params)
        except Exception as exc:  # noqa: BLE001 — зводимо до контракту
            raise _map_error(exc, self.api_key) from exc
        choice = resp.choices[0]
        usage = None
        usage = _usage(getattr(resp, "usage", None))
        return Result(text=choice.message.content or "", provider=self.name,
                      model=resp.model or params["model"], usage=usage,
                      finish_reason=choice.finish_reason)

    def stream(self, request: Request) -> Iterator[Chunk]:
        """Віддавати фрагменти в міру надходження. Останній фрагмент несе
        `usage` і `finish_reason` і порожній `text`."""
        client = self._get_client()
        params = self._params(request)
        params["stream"] = True
        if os.getenv("LLM_STREAM_USAGE", "1") == "1":
            params["stream_options"] = {"include_usage": True}
        try:
            stream = client.chat.completions.create(**params)
        except Exception as exc:  # noqa: BLE001
            raise _map_error(exc, self.api_key) from exc

        usage = None
        finish = None
        try:
            for chunk in stream:
                if getattr(chunk, "usage", None):
                    usage = _usage(chunk.usage)
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.finish_reason:
                    finish = choice.finish_reason
                text = choice.delta.content or ""
                if text:
                    yield Chunk(text=text)
        except ProviderError:
            raise
        except Exception as exc:  # noqa: BLE001 — обрив посеред потоку теж сюди
            raise _map_error(exc, self.api_key) from exc
        finally:
            # Закриваємо зʼєднання і при нормальному завершенні, і коли
            # споживач перестав читати (скасування, таймаут бездіяльності).
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass
        yield Chunk(text="", usage=usage, finish_reason=finish or "stop")
