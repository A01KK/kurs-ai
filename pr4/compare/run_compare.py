"""Прогін набору за трьох режимів і збереження результатів.

Режими (див. compare/README.md):
  fuzzy       — нечіткий запит: текст клієнта, одна інструкція в рядок;
  structured  — повна інструкція з прикладами, без правил і без історії;
  context     — інструкція + правила з context.md + історія в бюджеті + схема.

Запуск із папки pr4 (набір — compare/requests.json):

    python compare/run_compare.py                    # усі три режими
    python compare/run_compare.py --modes fuzzy,context

Діалоги проганяються послідовно. У режимі context кожна наступна репліка
йде з історією попередніх (так само, як у веб-застосунку). У режимах
fuzzy і structured історії немає: кожна репліка йде окремо. Саме це і
показує, що втрачається без історії.

Скрипт нічого не оцінює суб'єктивно. Він фіксує: чи пройшла відповідь
схему, скільки було спроб, чи спрацював резерв, тему, чи є номер
замовлення, токени, час. Якщо в requests.json задано `очікувана_тема`,
порівнюється тема. Висновки пишете ви.

Між викликами є пауза (--pause): безкоштовний рівень має ліміт на хвилину.
"""

import argparse
import json
import sys
import time
from pathlib import Path

COMPARE_DIR = Path(__file__).resolve().parent
PR4 = COMPARE_DIR.parent
RESULTS_DIR = COMPARE_DIR / "results"
sys.path.insert(0, str(PR4))

from app import llm  # noqa: E402

ALL_MODES = ["fuzzy", "structured", "context"]


def load_requests() -> dict:
    path = COMPARE_DIR / "requests.json"
    if not path.exists():
        sys.exit("Немає compare/requests.json. Скопіюйте requests.example.json і доповніть.")
    return json.loads(path.read_text(encoding="utf-8"))


def _row(label: str, mode: str, item_kind: str, outcome: dict | None,
         error: Exception | None, expected_topic: str | None) -> dict:
    row = {"звернення": label, "вид": item_kind, "режим": mode}
    if error is not None:
        row.update(ok=False, status=error.status_code, error=str(error))
        return row

    result = outcome["result"]
    topic = result["topic"] if result else None
    row.update(
        ok=True,
        schema_ok=outcome["schema_ok"],
        schema_ok_first_try=outcome["schema_ok_first_try"],
        attempts=outcome["attempts"],
        fallback=outcome["fallback"],
        topic=topic,
        topic_match=(topic == expected_topic) if (expected_topic and topic) else None,
        based_on_rules=result["based_on_rules"] if result else None,
        escalate=outcome["escalate"],
        order_number=result["order_number"] if result else None,
        reply=(result["reply"] if result else outcome["raw"]) or "",
        warnings=outcome["warnings"],
        prompt_tokens=(outcome["usage"] or {}).get("prompt_tokens"),
        completion_tokens=(outcome["usage"] or {}).get("completion_tokens"),
        estimated_prompt_tokens=outcome["estimated_prompt_tokens"],
        elapsed=outcome["elapsed"],
        history_turns_sent=outcome["history_turns_sent"],
        format_used=outcome["format_used"],
    )
    return row



def run_single(mode: str, items: list[dict], context: str, pause: float) -> list[dict]:
    rows = []
    for index, item in enumerate(items, start=1):
        label = f"звернення {index}"
        try:
            out = llm.ask(item["текст"], [], context, mode=mode)
            row = _row(label, mode, item.get("вид", ""), out, None, item.get("очікувана_тема"))
        except llm.LLMError as exc:
            row = _row(label, mode, item.get("вид", ""), None, exc, None)
        rows.append(row)
        print(f"  [{mode}] {label} ({item.get('вид', '')}): " + _short(row))
        time.sleep(pause)
    return rows


def run_dialog(mode: str, dialog: dict, index: int, context: str, pause: float) -> list[dict]:
    rows = []
    history: list[dict] = []
    for turn_no, text in enumerate(dialog["репліки"], start=1):
        label = f"діалог {index}, репліка {turn_no}"
        # Історія лише в режимі context — так само, як у веб-застосунку.
        sent_history = list(history) if mode == "context" else []
        try:
            out = llm.ask(text, sent_history, context if mode != "fuzzy" else "", mode=mode)
            row = _row(label, mode, dialog.get("вид", ""), out, None, dialog.get("очікувана_тема"))
            row["перевіряє"] = dialog.get("перевіряє", "")
            if out["result"]:
                history.append({"role": "user", "content": text})
                history.append({"role": "assistant", "content": out["result"]["reply"]})
            else:
                # Без схеми в історію йде сирий текст, як його побачив би клієнт.
                history.append({"role": "user", "content": text})
                history.append({"role": "assistant", "content": out["raw"] or ""})
        except llm.LLMError as exc:
            row = _row(label, mode, dialog.get("вид", ""), None, exc, None)
            row["перевіряє"] = dialog.get("перевіряє", "")
        rows.append(row)
        print(f"  [{mode}] {label}: " + _short(row))
        time.sleep(pause)
    return rows


def _short(row: dict) -> str:
    if not row["ok"]:
        return f"помилка {row['status']}"
    return (f"схема={'так' if row['schema_ok'] else 'ні'} спроб={row['attempts']} "
            f"тема={row['topic']} час={row['elapsed']} с")


def summarize(mode: str, rows: list[dict]) -> None:
    print(f"\n=== режим: {mode} ===")
    print("| звернення | вид | схема | спроб | тема | резерв | час, с | токени запит/відп. | відповідь (початок) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["ok"]:
            text = r["reply"].replace("\n", " ")[:60]
            tokens = f"{r['prompt_tokens']}/{r['completion_tokens']}"
            print(f"| {r['звернення']} | {r['вид']} | {'так' if r['schema_ok'] else 'ні'} | "
                  f"{r['attempts']} | {r['topic']} | {'так' if r['fallback'] else '—'} | "
                  f"{r['elapsed']} | {tokens} | {text} |")
        else:
            print(f"| {r['звернення']} | {r['вид']} | помилка {r['status']} | — | — | — | — | — | {r['error']} |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Порівняння режимів на наборі звернень.")
    parser.add_argument("--modes", default=",".join(ALL_MODES),
                        help="режими через кому: fuzzy, structured, context")
    parser.add_argument("--pause", type=float, default=5.0, help="пауза між викликами, с")
    args = parser.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in ALL_MODES:
            sys.exit(f"Невідомий режим {m!r}. Можливі: {', '.join(ALL_MODES)}")

    data = load_requests()
    singles = data.get("звернення", [])
    dialogs = data.get("діалоги", [])
    context = (PR4 / "context.md").read_text(encoding="utf-8")

    RESULTS_DIR.mkdir(exist_ok=True)
    for mode in modes:
        print(f"\nРежим {mode}: {len(singles)} звернень, {len(dialogs)} діалогів")
        rows = run_single(mode, singles, context, args.pause)
        for i, dialog in enumerate(dialogs, start=1):
            rows += run_dialog(mode, dialog, i, context, args.pause)
        out = RESULTS_DIR / f"{mode}.json"
        out.write_text(json.dumps({"mode": mode, "rows": rows}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        summarize(mode, rows)
        print(f"\nЗбережено: {out}")


if __name__ == "__main__":
    main()
