import copy
import json
import re

import jsonschema
from jsonschema.exceptions import best_match

KINDS = ["return", "cancel", "status", "other"]
REASONS = ["not_suitable", "defect", "wrong_item", "damaged"]

_SCHEMA = {
    "type": "object",
    "properties": {
        "kinds": {
            "type": "array",
            "minItems": 1,
            "maxItems": 3,
            "uniqueItems": True,
            "items": {"type": "string", "enum": KINDS},
        },
        "order_id": {"type": ["string", "null"], "pattern": "^[0-9]{5}$"},
        "item": {"type": ["string", "null"], "maxLength": 120},
        "quantity": {"type": ["integer", "null"], "minimum": 1, "maximum": 10},
        "reason": {"type": ["string", "null"], "enum": REASONS + [None]},
    },
    "required": ["kinds", "order_id", "item", "quantity", "reason"],
    "additionalProperties": False,
}

_VALIDATOR = jsonschema.Draft202012Validator(_SCHEMA)
jsonschema.Draft202012Validator.check_schema(_SCHEMA)


class SchemaError(ValueError):
    pass


def request_schema() -> dict:
    return copy.deepcopy(_SCHEMA)


def _normalize(data: dict) -> dict:
    if isinstance(data.get("order_id"), str):
        cleaned = re.sub(r"[\s№#]", "", data["order_id"])
        data["order_id"] = cleaned or None
    if isinstance(data.get("item"), str) and not data["item"].strip():
        data["item"] = None
    return data


def validate(raw: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip())
    try:
        data = json.loads(text)
    except ValueError:
        raise SchemaError("відповідь не є JSON")
    if not isinstance(data, dict):
        raise SchemaError("відповідь має бути JSON-обʼєктом")
    data = _normalize(data)
    error = best_match(_VALIDATOR.iter_errors(data))
    if error is not None:
        where = ".".join(str(part) for part in error.path) or "корінь"
        raise SchemaError(f"не відповідає схемі в полі «{where}»: {error.message}")
    return data
