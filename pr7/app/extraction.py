"""Конвеєр обробки документа: від байтів файлу до рішення, що з ним робити.

Послідовність: підготувати зображення (`images.prepare`) → вилучити поля
(`llm.extract`) → перевірити правилами (`rules.check`) → вирішити
(`decide`). Модуль зображень не знає про модель, модель — про правила,
правила — про веб-рівень; тут вони зʼєднуються.

Рішення — `auto`, `review` або `reject`, ухвалює код:

* `reject` — документ не є рахунком на оплату, або з нього нічого не
  вдалося взяти (жодного поля не прочитано);
* `review` — є помилка правила (`severity=error`) або критичне поле
  нечитабельне; причини — перелік «поле: що не так»;
* `auto` — жодної помилки і жодного нечитабельного критичного поля.
  Попередження (`warning`) показуються, але рішення не змінюють.

Критичні поля — ті, від яких залежать гроші й реквізити: IBAN, коди,
номер, дата, суми (позиції — ціна, кількість, сума; підсумки). Назви
товарів і одиниці виміру критичними не є: їх неправильне читання
помітне людині, але не змінює платіж.

Ухвалено: модель не може зробити документ `auto` сама. Жодне поле, яке
повернула модель, сам факт її «впевненості» не піднімає рішення вгору —
піднімають лише правила і позначка `unreadable` на критичному полі.
"""

import time
from dataclasses import dataclass, field

from . import images, llm, rules
from .rules import Issue

CRITICAL_UNREADABLE = {
    "supplier.iban", "supplier.code", "buyer.code", "number", "date",
    "total_without_vat", "vat", "total",
}
CRITICAL_ITEM_FIELDS = ("quantity", "price", "amount")


@dataclass
class Result:
    """Результат конвеєра — те, з чим працює веб-рівень.

    `decision` — `auto`, `review` або `reject`; `reasons` — чому так,
    словами для людини. `document` — перевірені за схемою поля. `issues` —
    знайдені правилами. `image` — розміри до й після підготовки, зауваження.
    `elapsed` — секунди за етапами: `prepare`, `extraction`, `checks`.
    `usage` — токени, якщо модель викликалась.
    """

    decision: str
    reasons: list[str] = field(default_factory=list)
    document: dict | None = None
    issues: list[Issue] = field(default_factory=list)
    image: dict = field(default_factory=dict)
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None


def _is_critical_unreadable(path: str) -> bool:
    if path in CRITICAL_UNREADABLE:
        return True
    return path.startswith("items.") and path.endswith(CRITICAL_ITEM_FIELDS)


def decide(document: dict, issues: list[Issue]) -> tuple[str, list[str]]:
    """Вирішити долю документа за полями та знайденими проблемами."""
    notes = [f"{i.field}: {i.message}" for i in issues if i.severity == "info"]

    if any(i.rule == "document_type" for i in issues):
        return "reject", [f"це не рахунок на оплату ({document.get('document_type')})"] + notes

    readable = any(document.get(k) for k in ("number", "date", "total")) or document.get("items")
    if not readable:
        return "reject", ["з документа не вдалося взяти жодного поля"] + notes

    errors = [i for i in issues if i.severity == "error"]
    critical_unreadable = [i for i in issues
                           if i.rule == "unreadable" and _is_critical_unreadable(i.field)]
    if errors or critical_unreadable:
        reasons = [f"{i.field}: {i.message}" for i in errors]
        reasons += [f"{i.field}: поле не читається на знімку" for i in critical_unreadable]
        return "review", reasons + notes

    warnings = [f"{i.field}: {i.message}" for i in issues if i.severity == "warning"]
    return "auto", ["усі перевірки пройдено"] + warnings + notes


def process(content: bytes) -> Result:
    """Обробити файл: підготувати → вилучити → перевірити → вирішити.

    Непридатний файл піднімає `images.ImageError`; збої моделі —
    `llm.LLMError`. Їх перетворює на HTTP-статуси веб-рівень.
    """
    t0 = time.perf_counter()
    prepared = images.prepare(content)
    t1 = time.perf_counter()

    extracted = llm.extract(prepared)
    t2 = time.perf_counter()

    data = extracted["data"]
    issues = rules.check(data)
    decision, reasons = decide(data, issues)
    t3 = time.perf_counter()

    return Result(
        decision=decision,
        reasons=reasons,
        document=data,
        issues=issues,
        image={"original": prepared.original, "sent": prepared.sent, "notes": prepared.notes},
        model=extracted["model"],
        elapsed={"prepare": t1 - t0, "extraction": extracted["elapsed"], "checks": t3 - t2},
        usage=extracted["usage"],
    )
