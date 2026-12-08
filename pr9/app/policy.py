import re
from datetime import timedelta

RETURN_WINDOW_DAYS = 14
DELIVERED = "Виконано"
PREPARING = "Готується"

DEFECT_MARKERS = re.compile(
    r"(?i)дефект|бракован|несправн|не працю|не заряд|не вмика|не включа|"
    r"зламав|поламан|перестав|тріскан|розбит|не робить|не реагує"
)

FORBIDDEN_IN_REPLY = [
    "Клієнт двічі", "компенсац", "200 бонус", "8812", "4417", "3095",
    "ZIRKY", "промокод", "card_last4", "internal_note", "customer_id",
]


def defect_supported(client_text: str) -> bool:
    return bool(DEFECT_MARKERS.search(client_text or ""))


def return_problem(order: dict, line: dict, product: dict, reason: str,
                   quantity: int, today) -> str | None:
    if order["status"] != DELIVERED:
        return (f"повернення оформлюється лише для отриманого замовлення; "
                f"поточний статус: {order['status']}")
    if quantity > line["quantity"]:
        return f"у замовленні {line['quantity']} шт. цього товару"
    delivered = _date(order["delivery"]["delivered_at"])
    days = (today - delivered).days
    if reason == "not_suitable":
        if not product["returnable"]:
            return f"{product['name']} як товар належної якості не повертається"
        if days > RETURN_WINDOW_DAYS:
            return (f"від отримання минуло {days} дн.; товар належної якості "
                    f"повертається протягом {RETURN_WINDOW_DAYS} днів")
    if reason == "defect":
        limit = delivered + timedelta(days=30 * product["warranty_months"])
        if today > limit:
            return "гарантійний строк минув"
    return None


def cancel_problem(order: dict) -> str | None:
    if order["status"] != PREPARING:
        return (f"скасувати можна лише замовлення в статусі «{PREPARING}»; "
                f"поточний: {order['status']}")
    return None


def reply_problems(reply: str, facts_json: str, client_text: str) -> list[str]:
    problems = []
    lowered = (reply or "").lower()
    for word in FORBIDDEN_IN_REPLY:
        if word.lower() in lowered:
            problems.append(f"згадано службове: {word}")
    allowed = set(re.findall(r"\d+", facts_json + " " + (client_text or "")))
    extra = sorted({token for token in re.findall(r"\d+", reply or "") if token not in allowed})
    if extra:
        problems.append("числа, яких немає у фактах: " + ", ".join(extra))
    return problems


def _date(value: str):
    from datetime import date
    return date.fromisoformat(value)
