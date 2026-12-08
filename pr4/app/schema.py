"""Контракт відповіді помічника: що саме модель має повернути і як це
перевіряється.

Окремий модуль навмисно. Схема — це домовленість між моделлю і рештою
застосунку, і вона не залежить від провайдера: змінивши модель або спосіб
виклику, схему ви не змінюєте. Веб-рівень і сторінка працюють лише з тим,
що пройшло перевірку тут.

Рішення, ухвалені тут:

* Схема написана вручну як JSON Schema і перевіряється пакетом `jsonschema`.
  Так видно кожне обмеження, а сама схема лишається простою: лише `string`,
  `boolean`, `enum` і `pattern`, без `null` і `$ref`. Це важливо, бо не всі
  провайдери приймають складні конструкції в `response_format`.
* Порожній рядок означає «немає»: `order_number == ""`, `clarifying_question == ""`.
  Так не треба розрізняти `null` і відсутнє поле.
* Тему, потребу в уточненні й «ґрунтується на правилах» визначає модель,
  бо це розуміння тексту. А от **чи передавати розмову оператору, вирішує
  код** (див. `llm.py`): модель не має права сама «відсунути» клієнта.
* Схема перевіряє форму. Зміст перевіряє `check_consistency`: номер
  замовлення має бути в розмові, а уточнення — із запитанням.
"""

import copy
import json
import re

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

TOPICS = [
    "delivery",        # доставка
    "payment",         # оплата
    "return",          # повернення
    "warranty",        # гарантія
    "order_change",    # зміна або скасування замовлення
    "support_hours",   # графік підтримки
    "out_of_scope",    # питання, яке не стосується правил магазину
]

_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        # Текст для клієнта — єдине поле, яке бачить клієнт напряму.
        "reply": {"type": "string", "minLength": 1, "maxLength": 1200},
        # Тема — за нею звернення йде до відділу. Лише з переліку.
        "topic": {"type": "string", "enum": TOPICS},
        # Чи відповідь узято з правил. False — правила про це мовчать.
        "based_on_rules": {"type": "boolean"},
        # Чи бракує даних, щоб відповісти, і тоді — одне запитання.
        "needs_clarification": {"type": "boolean"},
        "clarifying_question": {"type": "string", "maxLength": 300},
        # Номер замовлення з формату правил (шість цифр) або порожній рядок.
        "order_number": {"type": "string", "pattern": "^(\\d{6})?$"},
    },
    "required": [
        "reply",
        "topic",
        "based_on_rules",
        "needs_clarification",
        "clarifying_question",
        "order_number",
    ],
    "additionalProperties": False,
}

_VALIDATOR = Draft202012Validator(_OUTPUT_SCHEMA)

_CYRILLIC = re.compile(r"[А-Яа-яІіЇїЄєҐґ]")


class SchemaError(ValueError):
    """Відповідь моделі не пройшла перевірку.

    Текст винятку — пояснення, придатне для того, щоб повернути його моделі
    разом з проханням виправитися.
    """


def output_schema() -> dict:
    """Повернути JSON Schema відповіді помічника (копію, щоб її не зіпсували)."""
    return copy.deepcopy(_OUTPUT_SCHEMA)


def validate(raw: str) -> dict:
    """Перевірити сиру відповідь моделі за JSON Schema.

    Повертає розібраний словник або піднімає `SchemaError` з поясненням.
    Блоки коду з огорожею ``` вважаємо помилкою: контракт вимагає чистого
    JSON, і саме така відповідь має бути помічена, а не тихо виправлена.
    """
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise SchemaError(f"відповідь не є JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise SchemaError("відповідь має бути JSON-обʼєктом, а не списком чи значенням")

    errors = sorted(_VALIDATOR.iter_errors(data), key=lambda e: list(e.path))
    if errors:
        first: ValidationError = errors[0]
        where = ".".join(str(p) for p in first.path) or "корінь"
        raise SchemaError(f"поле «{where}»: {first.message}")
    return data


def check_consistency(data: dict, dialog_text: str) -> tuple[dict, list[str]]:
    """Перевірити те, що схема не виражає, і повернути (дані, попередження).

    * Уточнення без запитання — помилка: клієнт не знатиме, що відповісти.
      Піднімаємо `SchemaError`, щоб запит повторили.
    * Номер замовлення, якого немає в тексті клієнта, — вигадка. Не
      повертаємо його далі, а записуємо попередження.
    * Відповідь без кирилиці — ймовірно, не українською. Попередження.
    """
    warnings: list[str] = []
    data = dict(data)

    if data["needs_clarification"] and not data["clarifying_question"].strip():
        raise SchemaError("needs_clarification = true, але clarifying_question порожнє")

    number = data["order_number"]
    if number and not re.search(rf"(?<!\d){number}(?!\d)", dialog_text):
        data["order_number"] = ""
        warnings.append("order_number_not_in_dialog")

    if not _CYRILLIC.search(data["reply"]):
        warnings.append("reply_not_ukrainian")

    return data, warnings
