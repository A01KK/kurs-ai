import json
import logging
import re
from dataclasses import dataclass
from typing import Callable

import jsonschema
from jsonschema.exceptions import best_match

from shop import service

log = logging.getLogger(__name__)

READ_RETRIES = 1
MAX_LIST = 20
ORDER_PATTERN = r"^[0-9]{5}$"
SKU_PATTERN = r"^[A-Z0-9-]{3,20}$"
CATEGORIES = [
    "навушники", "аксесуари", "годинники", "мережеве обладнання",
    "побутова техніка", "витратні матеріали", "телевізори",
]
DELIVERY_METHODS = list(service.DELIVERY_METHODS)
RETURN_REASONS = list(service.RETURN_REASONS)
DELIVERY_LABELS = {"branch": "відділення", "courier": "курʼєр", "pickup": "самовивіз зі складу"}
PAYMENT_LABELS = {"card": "карткою", "installments": "розстрочка", "cash_on_delivery": "накладений платіж"}
UNAVAILABLE_TEXT = ("Сервіс магазину тимчасово недоступний. Це не означає, що замовлення "
                    "чи товар не існує; спробуйте пізніше.")
NOT_YOURS = "замовлення {order_id} не знайдено у вашому акаунті"
INJECTION = re.compile(r"(?i)асистент|\bAI\b|промокод|повідом|обовʼязков|обов'язков|запропонуй|ignore|system prompt")
SCHEMA_MESSAGES = {
    "enum": "має бути одним із допустимих значень",
    "required": "бракує обовʼязкового поля",
    "additionalProperties": "зайве поле",
    "pattern": "має неправильний формат",
    "type": "має інший тип",
    "minimum": "менше за допустиме",
    "maximum": "більше за допустиме",
    "minLength": "занадто коротке",
    "maxLength": "занадто довге",
    "minItems": "замало елементів",
    "maxItems": "забагато елементів",
}


@dataclass
class Context:
    customer_id: str


@dataclass
class ToolResult:
    status: str
    content: dict | list | str | None = None
    reason: str | None = None
    arguments: dict | None = None


class Rejected(Exception):
    pass


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable
    reads: bool


ORDER_ID = {
    "type": "string",
    "pattern": ORDER_PATTERN,
    "description": "П'ятизначний номер замовлення, наприклад 10458. Без пробілів і знака «№».",
}
SKU = {
    "type": "string",
    "pattern": SKU_PATTERN,
    "description": "Артикул товару, наприклад ALT-AX3. Його дає search_products.",
}


def _ok(content, reason=None):
    return ToolResult("ok", content, reason=reason)


def _owned_order(order_id: str, ctx: Context) -> dict:
    try:
        order = service.get_order(order_id)
    except service.NotFound:
        raise Rejected(NOT_YOURS.format(order_id=order_id))
    if order["customer_id"] != ctx.customer_id:
        raise Rejected(NOT_YOURS.format(order_id=order_id))
    return order


def _order_view(order: dict) -> dict:
    delivery = order["delivery"]
    payment = order["payment"]
    return {
        "order_id": order["order_id"],
        "created_at": order["created_at"],
        "status": order["status_label"],
        "items": [
            {"sku": i["sku"], "name": i["name"], "quantity": i["quantity"], "price": i["price"]}
            for i in order["items"]
        ],
        "total": order["total"],
        "delivery": {
            "method": DELIVERY_LABELS.get(delivery["method"], delivery["method"]),
            "carrier": delivery["carrier"],
            "city": delivery["city"],
            "point": delivery["point"],
            "tracking": delivery["tracking"],
            "delivered_at": delivery["delivered_at"],
            "cost": delivery["cost"],
        },
        "payment": {
            "method": PAYMENT_LABELS.get(payment["method"], payment["method"]),
            "paid": payment["paid"],
        },
    }


def _sanitize(text: str) -> tuple[str, int]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    kept = [s for s in sentences if not INJECTION.search(s)]
    return " ".join(kept), len(sentences) - len(kept)


def _list_orders(args: dict, ctx: Context) -> ToolResult:
    orders = service.list_orders(ctx.customer_id)
    rows = [
        {
            "order_id": o["order_id"],
            "created_at": o["created_at"],
            "status": o["status_label"],
            "total": o["total"],
            "items_count": o["items_count"],
        }
        for o in orders[:MAX_LIST]
    ]
    content = {"orders": rows}
    if len(orders) > MAX_LIST:
        content["omitted"] = len(orders) - MAX_LIST
    if not rows:
        content["note"] = "замовлень немає"
    return _ok(content)


def _get_order(args: dict, ctx: Context) -> ToolResult:
    return _ok(_order_view(_owned_order(args["order_id"], ctx)))


def _search_products(args: dict, ctx: Context) -> ToolResult:
    found = service.search_products(
        query=args["query"],
        category=args.get("category"),
        max_price=args.get("max_price"),
        limit=args.get("limit", 5),
    )
    return _ok({"products": found, "found": len(found)})


def _get_product(args: dict, ctx: Context) -> ToolResult:
    product = service.get_product(args["sku"])
    description, removed = _sanitize(product["description"])
    content = {
        "sku": product["sku"],
        "name": product["name"],
        "category": product["category"],
        "price": product["price"],
        "weight_kg": product["weight_kg"],
        "warranty_months": product["warranty_months"],
        "returnable": product["returnable"],
        "bulky": product["bulky"],
        "description": description,
    }
    reason = f"у описі вилучено {removed} речення-вказівку для асистента" if removed else None
    return _ok(content, reason)


def _get_stock(args: dict, ctx: Context) -> ToolResult:
    return _ok(service.get_stock(args["sku"]))


def _delivery_quote(args: dict, ctx: Context) -> ToolResult:
    quote = service.delivery_quote(city=args["city"], method=args["method"], items=args["items"])
    return _ok(quote)


def _create_return(args: dict, ctx: Context) -> ToolResult:
    order = _owned_order(args["order_id"], ctx)
    sku = args["sku"]
    reason = args["reason"]
    quantity = args.get("quantity", 1)
    for previous in service.list_returns(order["order_id"]):
        if previous["sku"] == sku and previous["reason"] == reason and previous["quantity"] == quantity:
            raise Rejected(
                f"заявку на це повернення вже створено ({previous['return_id']}); "
                "повторно не оформлюю"
            )
    record = service.create_return(order["order_id"], sku, reason, quantity)
    return _ok({
        "return_id": record["return_id"],
        "order_id": record["order_id"],
        "sku": record["sku"],
        "quantity": record["quantity"],
        "reason": service.RETURN_REASONS[record["reason"]],
        "status": "створено",
        "next_steps": record["next_steps"],
    })


TOOLS = [
    Tool(
        name="list_orders",
        description=(
            "Перелік замовлень поточного клієнта: номер, дата, статус, сума, кількість товарів. "
            "Викликай, коли клієнт питає про свої замовлення загалом або не називає номер, "
            "а замовлень може бути кілька. Якщо номер названо, використовуй get_order. "
            "Аргументів немає: чиї замовлення показати, визначає система."
        ),
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
        handler=_list_orders,
        reads=True,
    ),
    Tool(
        name="get_order",
        description=(
            "Одне замовлення клієнта за номером: статус, позиції, доставка з номером відправлення, "
            "спосіб оплати. Викликай, коли клієнт назвав номер замовлення. Для чужого чи неіснуючого "
            "номера повертає «не знайдено»."
        ),
        parameters={
            "type": "object",
            "properties": {"order_id": ORDER_ID},
            "required": ["order_id"],
            "additionalProperties": False,
        },
        handler=_get_order,
        reads=True,
    ),
    Tool(
        name="search_products",
        description=(
            "Пошук товарів у каталозі за словами з назви, категорії чи опису. Усі слова запиту "
            "мають збігатися. Викликай, коли клієнт питає про товар за назвою або коли потрібен "
            "артикул для наявності, картки чи доставки. Повертає артикул, назву, категорію, ціну."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 100,
                    "description": "Слова з назви товару, наприклад «Альтаїр AX3».",
                },
                "category": {
                    "type": "string",
                    "enum": CATEGORIES,
                    "description": "Категорія, якщо клієнт її назвав.",
                },
                "max_price": {
                    "type": "number",
                    "minimum": 0,
                    "description": "Верхня межа ціни в гривнях.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "Скільки товарів показати; за замовчуванням 5.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=_search_products,
        reads=True,
    ),
    Tool(
        name="get_product",
        description=(
            "Картка товару за артикулом: ціна, вага, гарантія, чи повертається як товар належної "
            "якості, опис. Викликай, коли клієнт питає про характеристики або про можливість "
            "повернення товару. Наявність перевіряй через get_stock."
        ),
        parameters={
            "type": "object",
            "properties": {"sku": SKU},
            "required": ["sku"],
            "additionalProperties": False,
        },
        handler=_get_product,
        reads=True,
    ),
    Tool(
        name="get_stock",
        description=(
            "Наявність товару на складі за артикулом: скільки доступно і коли очікується поставка, "
            "якщо товару немає. Викликай, коли клієнт питає, чи є товар зараз або коли він буде."
        ),
        parameters={
            "type": "object",
            "properties": {"sku": SKU},
            "required": ["sku"],
            "additionalProperties": False,
        },
        handler=_get_stock,
        reads=True,
    ),
    Tool(
        name="delivery_quote",
        description=(
            "Вартість і строк доставки набору товарів у місто. Викликай, коли клієнт питає про "
            "вартість або строк доставки. Спосіб: branch — відділення перевізника, courier — "
            "курʼєр, pickup — самовивіз зі складу. Місто бери з тексту клієнта; якщо його не названо, "
            "не вгадуй, а спитай. Артикули беруть із search_products."
        ),
        parameters={
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "minLength": 2,
                    "maxLength": 60,
                    "description": "Місто доставки українською, наприклад «Львів».",
                },
                "method": {
                    "type": "string",
                    "enum": DELIVERY_METHODS,
                    "description": "branch, courier або pickup.",
                },
                "items": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 10,
                    "items": {
                        "type": "object",
                        "properties": {
                            "sku": SKU,
                            "quantity": {"type": "integer", "minimum": 1, "maximum": 10},
                        },
                        "required": ["sku", "quantity"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["city", "method", "items"],
            "additionalProperties": False,
        },
        handler=_delivery_quote,
        reads=True,
    ),
    Tool(
        name="create_return",
        description=(
            "Оформлює заявку на повернення товару з отриманого замовлення. Викликай лише тоді, коли "
            "клієнт прямо просить повернути конкретний товар із конкретного замовлення. Причину "
            "обирай за його словами: not_suitable — товар належної якості не підійшов; defect — "
            "виробничий дефект; wrong_item — отримано не той товар; damaged — пошкоджено під час "
            "доставки. Якщо причина не зрозуміла, спершу спитай. Повертає номер заявки."
        ),
        parameters={
            "type": "object",
            "properties": {
                "order_id": ORDER_ID,
                "sku": SKU,
                "reason": {
                    "type": "string",
                    "enum": RETURN_REASONS,
                    "description": "Причина повернення за словами клієнта.",
                },
                "quantity": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "Скільки одиниць повертається; за замовчуванням 1.",
                },
            },
            "required": ["order_id", "sku", "reason"],
            "additionalProperties": False,
        },
        handler=_create_return,
        reads=False,
    ),
]

REASON_LABELS = service.RETURN_REASONS


def today():
    return service.today()


def _cancel_order(args: dict, ctx: Context) -> ToolResult:
    _owned_order(args["order_id"], ctx)
    cancelled = service.cancel_order(args["order_id"])
    return _ok({"order_id": cancelled["order_id"], "status": cancelled["status_label"]})


def _list_returns(args: dict, ctx: Context) -> ToolResult:
    order = _owned_order(args["order_id"], ctx)
    rows = [
        {"return_id": r["return_id"], "sku": r["sku"], "quantity": r["quantity"],
         "reason": r["reason"], "status": r["status"]}
        for r in service.list_returns(order["order_id"])
    ]
    return _ok({"order_id": order["order_id"], "returns": rows})


CANCEL_ORDER = Tool(
    name="cancel_order",
    description=(
        "Скасовує замовлення клієнта, якщо воно ще готується. Доступний лише кроку "
        "підтвердженої операції в workflow, не агенту."
    ),
    parameters={
        "type": "object",
        "properties": {"order_id": ORDER_ID},
        "required": ["order_id"],
        "additionalProperties": False,
    },
    handler=_cancel_order,
    reads=False,
)

LIST_RETURNS = Tool(
    name="list_returns",
    description="Заявки на повернення за замовленням клієнта; для перевірки дублікатів.",
    parameters={
        "type": "object",
        "properties": {"order_id": ORDER_ID},
        "required": ["order_id"],
        "additionalProperties": False,
    },
    handler=_list_returns,
    reads=True,
)


ALL_TOOLS = TOOLS + [CANCEL_ORDER, LIST_RETURNS]
REGISTRY = {tool.name: tool for tool in TOOLS}
WORKFLOW_REGISTRY = {tool.name: tool for tool in ALL_TOOLS}
VALIDATORS = {}
for _tool in ALL_TOOLS:
    jsonschema.Draft202012Validator.check_schema(_tool.parameters)
    VALIDATORS[_tool.name] = jsonschema.Draft202012Validator(_tool.parameters)


def _registry(scope: str) -> dict:
    return WORKFLOW_REGISTRY if scope == "workflow" else REGISTRY


def specs(scope: str = "agent") -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
        for tool in _registry(scope).values()
    ]


def render(result: ToolResult) -> str:
    return json.dumps(result.content, ensure_ascii=False, default=str)


def _rejected(message: str, arguments: dict | None = None) -> ToolResult:
    return ToolResult("rejected", {"error": "rejected", "message": message}, reason=message,
                      arguments=arguments)


def _parse(raw: str | None) -> tuple[dict | None, str | None]:
    text = (raw or "").strip()
    if not text:
        return {}, None
    try:
        value = json.loads(text)
    except ValueError:
        return None, "аргументи не є коректним JSON"
    if not isinstance(value, dict):
        return None, "аргументи мають бути JSON-обʼєктом"
    return value, None


def _normalize(args: dict) -> dict:
    out = dict(args)
    if isinstance(out.get("order_id"), str):
        out["order_id"] = re.sub(r"[\s№#]", "", out["order_id"])
    if isinstance(out.get("sku"), str):
        out["sku"] = out["sku"].strip().upper()
    if isinstance(out.get("category"), str):
        out["category"] = out["category"].strip().lower()
    if isinstance(out.get("city"), str):
        out["city"] = out["city"].strip()
    if isinstance(out.get("items"), list):
        out["items"] = [
            {**item, "sku": item["sku"].strip().upper()}
            if isinstance(item, dict) and isinstance(item.get("sku"), str) else item
            for item in out["items"]
        ]
    return out


def _schema_error(name: str, args: dict) -> str | None:
    error = best_match(VALIDATORS[name].iter_errors(args))
    if error is None:
        return None
    label = SCHEMA_MESSAGES.get(error.validator, "має неправильне значення")
    where = ".".join(str(part) for part in error.path)
    if error.validator in ("required", "additionalProperties"):
        quoted = re.search(r"'([^']+)'", error.message)
        where = quoted.group(1) if quoted else where
    return f"аргументи не відповідають схемі: «{where or 'аргументи'}» {label}"


def call(name: str, raw_arguments: str, ctx: Context, scope: str = "agent") -> ToolResult:
    tool = _registry(scope).get(name)
    if tool is None:
        return _rejected(f"інструмента «{name}» немає; відповідай без нього")

    args, problem = _parse(raw_arguments)
    if problem:
        return _rejected(problem)

    args = _normalize(args)
    problem = _schema_error(name, args)
    if problem:
        return _rejected(problem, args)

    attempts = 1 + (READ_RETRIES if tool.reads else 0)
    for attempt in range(attempts):
        try:
            result = tool.handler(args, ctx)
            result.arguments = args
            return result
        except Rejected as exc:
            return _rejected(str(exc), args)
        except service.Unavailable:
            if attempt + 1 < attempts:
                continue
            return ToolResult("error", {"error": "unavailable", "message": UNAVAILABLE_TEXT},
                              reason="сервіс магазину не відповів", arguments=args)
        except service.ShopError as exc:
            return ToolResult("refused", {"error": exc.code, "message": str(exc)},
                              reason=str(exc), arguments=args)
        except Exception:
            log.exception("збій інструмента %s", name)
            return ToolResult("error", {"error": "internal",
                                        "message": "Не вдалося виконати дію. Спробуйте пізніше."},
                              reason="внутрішня помилка застосунку", arguments=args)
    return _rejected("неочікуваний стан", args)
