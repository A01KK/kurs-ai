"""Прогін набору звернень за кількох конфігурацій і збереження результатів.

Скрипт не пише висновків за вас: він фіксує відповіді, час, довжину і
помилки, а порівнюєте й пишете висновки самі (див. compare/README.md).

Запуск із папки pr3 (набір береться з compare/requests.json):

    python compare/run_compare.py \\
        --config low:temperature=0.0 \\
        --config high:temperature=1.0

Формат --config: НАЗВА:параметр=значення[,параметр=значення...]
Можливі параметри: temperature, max_tokens, model. Не вказані беруться з .env.

Результати: compare/results/НАЗВА.json (по одному файлу на конфігурацію).
Між запитами є пауза: безкоштовний рівень має ліміт на хвилину, і без паузи
частина звернень отримає 429.
"""

import argparse
import json
import sys
import time
from pathlib import Path

COMPARE_DIR = Path(__file__).resolve().parent
PR3 = COMPARE_DIR.parent
RESULTS_DIR = COMPARE_DIR / "results"
sys.path.insert(0, str(PR3))

from app import llm  # noqa: E402

PARAM_TYPES = {"temperature": float, "max_tokens": int, "model": str}


def parse_config(raw: str) -> tuple[str, dict]:
    if ":" not in raw:
        sys.exit(f"Некоректна конфігурація {raw!r}: очікується НАЗВА:параметр=значення")
    name, _, pairs = raw.partition(":")
    params = {}
    for pair in filter(None, pairs.split(",")):
        key, _, value = pair.partition("=")
        if key not in PARAM_TYPES:
            sys.exit(f"Невідомий параметр {key!r}. Можливі: {', '.join(PARAM_TYPES)}")
        params[key] = PARAM_TYPES[key](value)
    return name.strip(), params


def load_requests() -> list[dict]:
    path = COMPARE_DIR / "requests.json"
    if not path.exists():
        sys.exit("Немає compare/requests.json. Скопіюйте requests.example.json і доповніть.")
    return json.loads(path.read_text(encoding="utf-8"))["звернення"]


def run_config(name: str, params: dict, items: list[dict], pause: float) -> list[dict]:
    context = (PR3 / "context.md").read_text(encoding="utf-8")
    rows = []
    for index, item in enumerate(items, start=1):
        row = {"id": index, "вид": item.get("вид", ""), "звернення": item["текст"]}
        try:
            result = llm.ask(item["текст"], context, **params)
            row.update(ok=True, status=200, **result)
        except llm.LLMError as exc:
            row.update(ok=False, status=exc.status_code, error=str(exc))
        rows.append(row)
        print(f"  [{name}] {index}/{len(items)} {row['вид']}: "
              f"{'OK ' + str(row.get('elapsed')) + ' с' if row['ok'] else 'помилка ' + str(row['status'])}")
        if index < len(items):
            time.sleep(pause)
    return rows


def summarize(name: str, rows: list[dict]) -> None:
    print(f"\n=== {name} ===")
    print("| № | вид | статус | час, с | токенів відп. | відповідь (початок) |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        if r["ok"]:
            tokens = r["usage"]["completion_tokens"] if r.get("usage") else "—"
            text = r["answer"].replace("\n", " ")[:70]
            print(f"| {r['id']} | {r['вид']} | 200 | {r['elapsed']} | {tokens} | {text} |")
        else:
            print(f"| {r['id']} | {r['вид']} | {r['status']} | — | — | {r['error']} |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Порівняння конфігурацій на наборі звернень.")
    parser.add_argument("--config", action="append", required=True,
                        help="НАЗВА:параметр=значення[,...] (можна кілька разів)")
    parser.add_argument("--pause", type=float, default=5.0,
                        help="пауза між запитами, секунди (типово 5)")
    args = parser.parse_args()

    items = load_requests()
    RESULTS_DIR.mkdir(exist_ok=True)
    for raw in args.config:
        name, params = parse_config(raw)
        print(f"\nКонфігурація {name}: {params or 'параметри з .env'}")
        rows = run_config(name, params, items, args.pause)
        out = RESULTS_DIR / f"{name}.json"
        out.write_text(json.dumps({"config": params, "rows": rows}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        summarize(name, rows)
        print(f"\nЗбережено: {out}")


if __name__ == "__main__":
    main()
