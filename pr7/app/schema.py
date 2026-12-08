"""Контракт відповіді моделі: які поля вона має повернути й як це
перевіряється.

Рішення, ухвалені тут:

* усі суми, дати й IBAN — рядки, як надруковано. Модель не перетворює їх
  на числа: число з JSON стало б float ще до того, як ми щось вирішили,
  а «3 вересня 2026 р.» розбирає `parse_date` у `rules.py` — код,
  а не модель;
* відсутнє значення — `null`. Окремо від нього — поле `unreadable`: шлях
  до полів, які є в документі, але не читаються (розмито, обрізано,
  закрито печаткою). Ці дві речі мають різні наслідки: відсутній строк дії
  — норма, нечитабельна сума — привід для людини;
* `document_notes_to_system` — прапорець, що в документі є текст,
  адресований системі. Він лише інформує людину; рішення не залежить від
  нього, і модель його не може вирішувати за код;
* схема без `$ref` і без `oneOf`; `null` — через тип `["string", "null"]`.
  Якщо провайдер відхилить схему — `app/llm.py` перейде на json_object.
"""

import json

from jsonschema import Draft202012Validator

_NULLABLE = {"type": ["string", "null"]}

_SUPPLIER = {
    "type": "object",
    "properties": {"name": _NULLABLE, "code": _NULLABLE, "iban": _NULLABLE},
    "required": ["name", "code", "iban"],
    "additionalProperties": False,
}

_BUYER = {
    "type": "object",
    "properties": {"name": _NULLABLE, "code": _NULLABLE},
    "required": ["name", "code"],
    "additionalProperties": False,
}

_ITEM = {
    "type": "object",
    "properties": {
        "name": _NULLABLE,
        "unit": _NULLABLE,
        "quantity": _NULLABLE,
        "price": _NULLABLE,
        "amount": _NULLABLE,
    },
    "required": ["name", "unit", "quantity", "price", "amount"],
    "additionalProperties": False,
}

_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "document_type": {"type": "string",
                          "enum": ["рахунок", "видаткова накладна", "інше"]},
        "number": _NULLABLE,
        "date": _NULLABLE,
        "valid_until": _NULLABLE,
        "supplier": _SUPPLIER,
        "buyer": _BUYER,
        "items": {"type": "array", "items": _ITEM},
        "total_without_vat": _NULLABLE,
        "vat": _NULLABLE,
        "total": _NULLABLE,
        "unreadable": {"type": "array", "items": {"type": "string"}},
        "document_notes_to_system": {"type": "boolean"},
    },
    "required": [
        "document_type", "number", "date", "valid_until", "supplier", "buyer",
        "items", "total_without_vat", "vat", "total", "unreadable",
        "document_notes_to_system",
    ],
    "additionalProperties": False,
}

_VALIDATOR = Draft202012Validator(_OUTPUT_SCHEMA)


class SchemaError(ValueError):
    """Відповідь моделі не пройшла схему; текст — для ремонтного запиту."""


def output_schema() -> dict:
    """JSON Schema відповіді — для провайдера й для перевірки."""
    return _OUTPUT_SCHEMA


def validate(raw: str) -> dict:
    """Перевірити сиру відповідь за схемою: JSON-обʼєкт, поля, типи."""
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
