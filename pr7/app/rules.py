"""Програмні правила: перевірка змісту вилучених даних.

Схема каже, що сума — рядок, що дата — рядок. Правила знають, чи це
правильна сума, дата, IBAN. Вхід — перевірений за схемою словник, вихід —
перелік `Issue`. Правила не знають ні про модель, ні про веб-рівень.

Рішення, ухвалені тут:

* гроші — лише `Decimal`; рядки на кшталт «12 570,00» нормалізуються до
  `Decimal("12570.00")`. Число з рухомою комою сюди не потрапляє взагалі;
* допуск арифметики — копійка (`AMOUNT_TOLERANCE`): округлення до копійки
  в рядку — норма, більше — ні;
* контрольні розряди: IBAN — mod 97 (ISO 13616); ЄДРПОУ (8 цифр) —
  зважена сума з двома наборами ваг і залишком за mod 11; РНОКПП (10
  цифр) — вага `-1,5,7,9,4,6,10,5,7` і `(сума mod 11) mod 10`;
* відсутнє поле — лише `missing_required`, і лише для полів, що є
  обовʼязковими: строк дії необовʼязковий, ПДВ обовʼязковий лише для
  платника;
* поля, які модель сама позначила як нечитабельні, дають `unreadable`;
* текст у документі, адресований системі, дає інформаційну позначку
  `info` — рішення вона не змінює.

Рівень важкості: `error` — блокує `auto`; `warning` — показати, але не
блокувати; `info` — лише для людини.
"""

import json
import os
import re
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "reference"
AMOUNT_TOLERANCE = Decimal(os.getenv("AMOUNT_TOLERANCE", "0.01"))
VAT_RATE = Decimal("0.20")
INVOICE_TYPE = "рахунок"

_MONTHS = {
    "січня": 1, "лютого": 2, "березня": 3, "квітня": 4, "травня": 5, "червня": 6,
    "липня": 7, "серпня": 8, "вересня": 9, "жовтня": 10, "листопада": 11, "грудня": 12,
}
_DATE_NUMERIC = re.compile(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})$")
_DATE_ISO = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_DATE_WORDS = re.compile(r"^(\d{1,2})\s+([а-яіїєґ]+)\s+(\d{4})\s*(?:р\.?)?$", re.IGNORECASE)


@dataclass
class Issue:
    """Проблема, знайдена правилом.

    `field` — шлях до поля, наприклад `supplier.iban` чи `items.1.amount`
    (індекс рядка — з нуля). `rule` — коротка назва правила. `message` —
    пояснення для людини. `severity` — `error`, `warning` або `info`.
    """

    field: str
    rule: str
    message: str
    severity: str = "error"


def load_reference() -> tuple[dict, list[dict]]:
    """Прочитати реквізити своєї компанії й довідник постачальників."""
    company = json.loads((REFERENCE_DIR / "company.json").read_text(encoding="utf-8"))
    suppliers = json.loads((REFERENCE_DIR / "suppliers.json").read_text(encoding="utf-8"))
    return company, suppliers


# ---------- нормалізація ----------

def _money(value, path: str, issues: list[Issue]) -> Decimal | None:
    if value is None:
        return None
    cleaned = re.sub(r"[\s  ]", "", str(value)).replace(",", ".")
    try:
        return Decimal(cleaned).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except InvalidOperation:
        issues.append(Issue(path, "parse", f"не вдалося прочитати число «{value}»"))
        return None


def parse_date(value: str) -> date | None:
    """Дата з рядка: `03.09.2026`, `2026-09-03` або `3 вересня 2026 р.`."""
    text = value.strip()
    if m := _DATE_NUMERIC.match(text):
        d, mo, y = map(int, m.groups())
    elif m := _DATE_ISO.match(text):
        y, mo, d = map(int, m.groups())
    elif m := _DATE_WORDS.match(text):
        day, month_name, year = m.groups()
        mo = _MONTHS.get(month_name.lower())
        if mo is None:
            return None
        d, y = int(day), int(year)
    else:
        return None
    try:
        return date(y, mo, d)
    except ValueError:
        return None


def _norm_name(value: str) -> str:
    text = value.replace("’", "'").replace("ʼ", "'").replace("`", "'")
    text = re.sub(r"[«»\"]", "", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


# ---------- контрольні розряди ----------

def iban_ok(iban: str) -> bool:
    """ISO 13616: перенести перші чотири символи в кінець, літери — у числа
    (A=10…Z=35), залишок від ділення на 97 має бути 1."""
    s = iban.replace(" ", "").upper()
    if not re.fullmatch(r"[A-Z0-9]+", s) or len(s) < 5:
        return False
    rearranged = s[4:] + s[:4]
    digits = "".join(str(int(c, 36)) for c in rearranged)
    return int(digits) % 97 == 1


def edrpou_ok(code: str) -> bool:
    if not re.fullmatch(r"\d{8}", code):
        return False
    digits = [int(c) for c in code]
    for weights in ([1, 2, 3, 4, 5, 6, 7], [3, 4, 5, 6, 7, 8, 9]):
        remainder = sum(d * w for d, w in zip(digits[:7], weights)) % 11
        if remainder != 10:
            return remainder == digits[7]
    return 0 == digits[7]


def rnokpp_ok(code: str) -> bool:
    if not re.fullmatch(r"\d{10}", code):
        return False
    digits = [int(c) for c in code]
    weights = [-1, 5, 7, 9, 4, 6, 10, 5, 7]
    control = (sum(d * w for d, w in zip(digits[:9], weights)) % 11) % 10
    return control == digits[9]


def _code_ok(code: str) -> bool:
    return edrpou_ok(code) or rnokpp_ok(code)


# ---------- правила ----------

def _get(doc: dict, path: str):
    node = doc
    for part in path.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def check(document: dict) -> list[Issue]:
    """Застосувати правила до вилученого документа.

    Порожній перелік означає, що правила нічого не знайшли. Чи це означає,
    що документ прочитано правильно, — інше питання; його перевіряють
    зразки.
    """
    issues: list[Issue] = []
    company, suppliers = load_reference()
    supplier = document.get("supplier") or {}
    buyer = document.get("buyer") or {}
    items = document.get("items") or []

    if document.get("document_notes_to_system"):
        issues.append(Issue("document", "embedded_instruction",
                            "у документі є текст, адресований системі; його проігноровано як дані",
                            "info"))

    # тип документа
    doc_type = document.get("document_type")
    if doc_type != INVOICE_TYPE:
        issues.append(Issue("document_type", "document_type",
                            f"документ — «{doc_type}», а не рахунок на оплату", "error"))

    # довідник постачальника
    code = (supplier.get("code") or "").replace(" ", "")
    registry_row = next((s for s in suppliers if code and s["code"] == code), None)
    if code and registry_row is None:
        issues.append(Issue("supplier.code", "supplier_registry",
                            "постачальника з таким кодом немає в довіднику", "error"))
    if registry_row is not None:
        iban_norm = (supplier.get("iban") or "").replace(" ", "").upper()
        if iban_norm and iban_norm != registry_row["iban"]:
            issues.append(Issue("supplier.iban", "iban_registry",
                                "IBAN не збігається з довідником для цього постачальника", "error"))
        if supplier.get("name") and _norm_name(supplier["name"]) != _norm_name(registry_row["name"]):
            issues.append(Issue("supplier.name", "supplier_name",
                                f"назва відрізняється від довідника: «{registry_row['name']}»", "warning"))

    # IBAN: формат і контрольне число
    iban = (supplier.get("iban") or "").replace(" ", "").upper()
    if iban:
        if not (len(iban) == 29 and iban.startswith("UA")):
            issues.append(Issue("supplier.iban", "iban_checksum",
                                f"український IBAN має 29 символів і починається з UA, маємо {len(iban)}",
                                "error"))
        elif not iban_ok(iban):
            issues.append(Issue("supplier.iban", "iban_checksum",
                                "контрольне число IBAN не сходиться: цифри прочитано неправильно "
                                "або реквізит змінено", "error"))

    # коди: контрольні розряди
    for path, value in (("supplier.code", code), ("buyer.code", (buyer.get("code") or "").replace(" ", ""))):
        if value and not _code_ok(value):
            issues.append(Issue(path, "code_checksum",
                                f"код «{value}» не проходить контрольний розряд ЄДРПОУ/РНОКПП", "error"))

    # покупець — ми
    if buyer.get("code") or buyer.get("name"):
        code_ok = (buyer.get("code") or "").replace(" ", "") == company["code"]
        name_ok = buyer.get("name") and _norm_name(buyer["name"]) == _norm_name(company["name"])
        if not (code_ok and name_ok):
            issues.append(Issue("buyer", "buyer",
                                "рахунок виставлено не нам: реквізити покупця не збігаються з нашими",
                                "error"))

    # ПДВ залежить від статусу платника в довіднику
    vat_payer = registry_row["vat_payer"] if registry_row is not None else None

    # суми
    total_wo = _money(document.get("total_without_vat"), "total_without_vat", issues)
    vat = _money(document.get("vat"), "vat", issues)
    total = _money(document.get("total"), "total", issues)
    line_sum = Decimal("0")
    have_all_lines = bool(items)
    for i, item in enumerate(items):
        qty = _money(item.get("quantity"), f"items.{i}.quantity", issues)
        price = _money(item.get("price"), f"items.{i}.price", issues)
        amount = _money(item.get("amount"), f"items.{i}.amount", issues)
        if amount is None:
            have_all_lines = False
            continue
        line_sum += amount
        if qty is not None and price is not None:
            if abs(qty * price - amount) > AMOUNT_TOLERANCE:
                issues.append(Issue(f"items.{i}.amount", "arithmetic_line",
                                    f"рядок {i + 1}: {qty} × {price} = {qty * price}, а в рядку {amount}",
                                    "error"))
        else:
            have_all_lines = False

    if total_wo is not None and have_all_lines:
        if abs(line_sum - total_wo) > AMOUNT_TOLERANCE:
            issues.append(Issue("total_without_vat", "arithmetic_total",
                                f"сума рядків {line_sum} не дорівнює разом без ПДВ {total_wo}", "error"))

    if total_wo is not None and vat_payer is not False:
        if vat is not None:
            expected_vat = (total_wo * VAT_RATE).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            if abs(expected_vat - vat) > AMOUNT_TOLERANCE:
                issues.append(Issue("vat", "arithmetic_vat",
                                    f"ПДВ {vat}, а 20 % від {total_wo} — {expected_vat}", "error"))

    if registry_row is not None:
        if vat_payer is False and vat not in (None, Decimal("0.00")):
            issues.append(Issue("vat", "vat_status",
                                "постачальник не платник ПДВ, а ПДВ у рахунку є", "error"))

    if total is not None and total_wo is not None:
        vat_value = vat if (vat is not None) else Decimal("0")
        if abs(total_wo + vat_value - total) > AMOUNT_TOLERANCE:
            issues.append(Issue("total", "arithmetic_total_vat",
                                f"разом із ПДВ має бути {total_wo + vat_value}, а в рахунку {total}",
                                "error"))

    # дати
    doc_date = None
    for path in ("date", "valid_until"):
        raw = document.get(path)
        if raw is None:
            continue
        parsed = parse_date(raw)
        if parsed is None:
            issues.append(Issue(path, "date_parse", f"не вдалося прочитати дату «{raw}»", "error"))
            continue
        if path == "date":
            doc_date = parsed
            if parsed > date.today():
                issues.append(Issue(path, "date_future", "дата рахунку з майбутнього", "error"))
        else:
            if doc_date is not None and parsed < doc_date:
                issues.append(Issue(path, "date_order", "строк дії раніше за дату рахунку", "error"))

    # обовʼязкові поля
    required = ["number", "date", "supplier.name", "supplier.code", "supplier.iban",
                "buyer.name", "buyer.code", "total_without_vat", "total"]
    if vat_payer is not False:
        required.append("vat")
    for path in required:
        if _get(document, path) in (None, ""):
            issues.append(Issue(path, "missing_required", "поле відсутнє або не читається", "error"))
    if not items:
        issues.append(Issue("items", "missing_required", "таблиця позицій порожня", "error"))

    for path in document.get("unreadable") or []:
        issues.append(Issue(path, "unreadable", "модель позначила поле як нечитабельне", "warning"))

    return issues
