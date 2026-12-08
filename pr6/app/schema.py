"""Контракт відповіді моделі: що саме вона має повернути і як це
перевіряється.

Три поля — домовленість між моделлю і рештою застосунку:
* `answer` — текст для клієнта;
* `found` — чи модель вважає, що відповідь є у фрагментах;
* `sources` — номери фрагментів, на які вона спирається.

Схема перевіряє лише форму. Чи існують названі номери серед показаних
фрагментів, чи не порожній перелік за `found=true` і чи не вигадано
число — перевірка змісту, вона в `app/rag.py`. Модель не може тут
«знайти відповідь» самим лише полем: поле — це її твердження, яке код
звіряє.

Схема без `null` і `$ref`: провайдер приймає простий підмножину
JSON Schema, так само як у ПР4.
"""

import json

from jsonschema import Draft202012Validator

_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "minLength": 1, "maxLength": 1500},
        "found": {"type": "boolean"},
        "sources": {"type": "array", "items": {"type": "integer"}, "maxItems": 10},
    },
    "required": ["answer", "found", "sources"],
    "additionalProperties": False,
}

_VALIDATOR = Draft202012Validator(_OUTPUT_SCHEMA)


class SchemaError(ValueError):
    """Відповідь моделі не є JSON за схемою; текст помилки — для повтору."""


def output_schema() -> dict:
    """JSON Schema відповіді — передається провайдеру й використовується для перевірки."""
    return _OUTPUT_SCHEMA


def validate(raw: str) -> dict:
    """Перевірити сиру відповідь моделі за схемою.

    Блок коду з огорожею ``` — помилка: контракт вимагає чистого JSON,
    і така відповідь має бути помічена, а не тихо виправлена.
    """
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise SchemaError(f"відповідь не є JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise SchemaError("відповідь має бути JSON-обʼєктом")
    errors = sorted(_VALIDATOR.iter_errors(data), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        where = ".".join(str(p) for p in first.path) or "корінь"
        raise SchemaError(f"поле «{where}»: {first.message}")
    return data
