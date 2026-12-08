"""Підставний провайдер: поводиться як справжній, але без мережі й ключа —
і збоїть тоді, коли ви просите.

Рішення:

* текст — `reply_example` зі зразка за `metadata["request_id"]`. Невідоме
  звернення дає сталий рядок з ввічливим поясненням; запит не падає.
* налаштування читаються з `os.environ` на кожному виклику. `.env`
  завантажується один раз при старті (`load_dotenv` без перезапису), тож
  змінити його без перезапуску не можна, а змінні середовища — можна.
  Сценарії eval/ цим користуються.
* збої за `MOCK_FAILURE_PLAN` (список на номер спроби, наприклад
  `unavailable,unavailable,ok`) — відтворюваний порядок. Якщо плану немає,
  діє `MOCK_FAILURE_RATE` з випадковістю.
* `timeout` — провайдер мовчить довше за `LLM_TIMEOUT`: затримка перед
  першим фрагментом `MOCK_HANG_MS`. Шлюз покине спробу; потік-робітник
  доспить і закриється, бо споживач перестав читати.
* `rate_limit` — 429 з `MOCK_RETRY_AFTER` секунд.
* `mid_stream` — обрив після `MOCK_MID_STREAM_AT` фрагментів.
* usage: мок «рахує» токени за довжиною (≈3 символи на токен) і віддає
  їх у фінальному фрагменті, як справжній провайдер із `include_usage`.
  Обрив або скасування — usage немає, вартість оцінюється з позначкою.
* скасування: генератор закривається, коли шлюз перестає читати, тож
  затримки припиняються.
"""

import math
import os
import random
import time
from typing import Iterator

from ..samples import get as get_sample
from .base import Chunk, ProviderError, Request, Result

FALLBACK_TEXT = (
    "Добрий день! Дякуємо за звернення. Ми перевіримо ваше питання та "
    "відповімо найближчим часом. З повагою, служба підтримки «Сузірʼя»."
)
IMMEDIATE_KINDS = {"rate_limit", "unavailable", "auth", "bad_request"}


def _f(name: str, default: str) -> float:
    return float(os.getenv(name, default))


def _cfg() -> dict:
    return {
        "first_ms": _f("MOCK_FIRST_DELAY_MS", "600"),
        "delay_ms": _f("MOCK_DELAY_MS", "40"),
        "rate": _f("MOCK_FAILURE_RATE", "0"),
        "kind": os.getenv("MOCK_FAILURE_KIND", "unavailable"),
        "plan": [p.strip() for p in os.getenv("MOCK_FAILURE_PLAN", "").split(",") if p.strip()],
        "hang_ms": _f("MOCK_HANG_MS", "60000"),
        "retry_after": _f("MOCK_RETRY_AFTER", "2"),
        "mid_at": int(os.getenv("MOCK_MID_STREAM_AT", "5")),
        "chunk_words": int(os.getenv("MOCK_CHUNK_WORDS", "3")),
    }


def _reply_text(request: Request) -> str:
    sample = get_sample(str(request.metadata.get("request_id", "")))
    if sample and sample.get("reply_example"):
        return sample["reply_example"]
    return FALLBACK_TEXT


def _planned_failure(request: Request, cfg: dict) -> str | None:
    """Який збій підготувати для цієї спроби (None — нічого)."""
    if cfg["plan"]:
        attempt = int(request.metadata.get("attempt", 1))
        kind = cfg["plan"][min(attempt, len(cfg["plan"])) - 1]
        return None if kind in ("ok", "") else kind
    if cfg["rate"] > 0 and random.random() < cfg["rate"]:
        return cfg["kind"]
    return None


def _error(kind: str, cfg: dict) -> ProviderError:
    if kind == "rate_limit":
        return ProviderError("rate_limit", "Провайдер тимчасово обмежив запити.",
                             retryable=True, retry_after=cfg["retry_after"],
                             detail="mock 429")
    if kind == "auth":
        return ProviderError("auth", "Ключ доступу до моделі відхилено. Повідомте адміністратора.",
                             retryable=False, detail="mock 401")
    if kind == "bad_request":
        return ProviderError("bad_request", "Провайдер не прийняв запит.",
                             retryable=False, detail="mock 400")
    if kind == "timeout":
        return ProviderError("timeout", "Провайдер не відповів вчасно.",
                             retryable=True, detail="mock: мовчання")
    if kind == "mid_stream":
        return ProviderError("unavailable", "Зʼєднання з провайдером обірвалося.",
                             retryable=True, detail="mock: обрив посеред потоку")
    return ProviderError("unavailable", "Провайдер тимчасово недоступний.",
                         retryable=True, detail="mock 503")


def _split(text: str, words: int) -> list[str]:
    tokens = text.split(" ")
    pieces: list[str] = []
    for i in range(0, len(tokens), words):
        part = " ".join(tokens[i:i + words])
        pieces.append(part + (" " if i + words < len(tokens) else ""))
    return pieces


class MockProvider:
    """Провайдер без моделі: канонічні тексти, затримки, збої на вимогу."""

    name = "mock"
    model = "mock-1"

    def stream(self, request: Request) -> Iterator[Chunk]:
        cfg = _cfg()
        kind = _planned_failure(request, cfg)
        if kind in IMMEDIATE_KINDS:
            raise _error(kind, cfg)
        if kind == "timeout":
            time.sleep(cfg["hang_ms"] / 1000)
            raise _error(kind, cfg)

        time.sleep(cfg["first_ms"] / 1000)
        pieces = _split(_reply_text(request), cfg["chunk_words"])
        for i, piece in enumerate(pieces):
            if kind == "mid_stream" and i == cfg["mid_at"]:
                raise _error(kind, cfg)
            yield Chunk(text=piece)
            time.sleep(cfg["delay_ms"] / 1000)
        prompt_chars = sum(len(str(msg.get("content", ""))) for msg in request.messages)
        out_chars = len("".join(pieces))
        p_tok = math.ceil(prompt_chars / 3)
        c_tok = math.ceil(out_chars / 3)
        yield Chunk(text="", usage={"prompt_tokens": p_tok, "completion_tokens": c_tok,
                                    "total_tokens": p_tok + c_tok, "cached_tokens": 0},
                    finish_reason="stop")

    def complete(self, request: Request) -> Result:
        """Відповідь цілком — ті самі затримки й збої, що в `stream`."""
        text, usage, finish = [], None, None
        started = time.monotonic()
        for chunk in self.stream(request):
            text.append(chunk.text)
            usage = chunk.usage or usage
            finish = chunk.finish_reason or finish
        return Result(text="".join(text), provider=self.name, model=self.model,
                      usage=usage, finish_reason=finish,
                      elapsed=round(time.monotonic() - started, 3))
