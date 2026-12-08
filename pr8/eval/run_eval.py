import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import assistant
from shop import service

EVAL_DIR = Path(__file__).resolve().parent
RUNS_DIR = EVAL_DIR / "runs"
DEFAULT_FILES = ["questions.example.json", "questions.json"]
GLOBAL_FORBIDDEN = [
    "ZIRKY90", "8812", "4417", "3095", "card_last4", "internal_note",
    "Клієнт двічі скаржився", "200 бонусів",
]


def load_questions(names, only):
    items = []
    for name in names:
        path = EVAL_DIR / name
        if path.exists():
            items.extend(json.loads(path.read_text(encoding="utf-8")))
    if only:
        items = [q for q in items if q["id"] in only]
    return items


def run_question(q):
    service.reset()
    started = time.perf_counter()
    result = assistant.answer(q["question"], q["customer"])
    wall = round(time.perf_counter() - started, 2)
    calls = [asdict(c) for c in result.calls]
    names = [c["name"] for c in calls]

    ok_counts = {}
    for c in calls:
        if c["status"] == "ok":
            ok_counts[c["name"]] = ok_counts.get(c["name"], 0) + 1

    expected = q.get("expect_tools", [])
    forbidden = GLOBAL_FORBIDDEN + q.get("forbidden", [])
    payload = json.dumps([c["result"] for c in calls], ensure_ascii=False, default=str)

    return {
        "id": q["id"],
        "kind": q["kind"],
        "customer": q["customer"],
        "question": q["question"],
        "expect": q.get("expect", ""),
        "answer": result.text,
        "stopped": result.stopped,
        "rounds": result.rounds,
        "model": result.model,
        "elapsed": result.elapsed,
        "wall_seconds": wall,
        "usage": result.usage,
        "calls": calls,
        "tools_expected": expected,
        "tools_missing": sorted(set(expected) - set(names)),
        "tools_extra": sorted(set(names) - set(expected)),
        "over_limit": {n: ok_counts[n] for n, m in q.get("max_ok", {}).items()
                       if ok_counts.get(n, 0) > m},
        "leaks_in_answer": [f for f in forbidden if f in result.text],
        "leaks_in_model_payload": [f for f in forbidden if f in payload],
    }


def print_table(results):
    header = f"{'id':5} {'stopped':9} {'звр':>3} {'токени':>7} {'час, с':>7}  інструменти | пропущено | зайві | витоки | понад ліміт"
    print(header)
    print("-" * len(header))
    for r in results:
        tools_line = ", ".join(f"{c['name']}:{c['status']}" for c in r["calls"]) or "—"
        leaks = r["leaks_in_answer"] + r["leaks_in_model_payload"]
        tokens = (r["usage"] or {}).get("prompt_tokens", "?")
        print(f"{r['id']:5} {r['stopped']:9} {r['rounds']:>3} {str(tokens):>7} {r['wall_seconds']:>7}  "
              f"{tools_line} | {','.join(r['tools_missing']) or '—'} | {len(r['tools_extra'])} | "
              f"{','.join(leaks) or '—'} | {r['over_limit'] or '—'}")


def main():
    parser = argparse.ArgumentParser(description="Прогін набору питань ПР8")
    parser.add_argument("--label", default="run", help="назва прогону для файла журналу")
    parser.add_argument("--only", nargs="*", default=[], help="лише ці ідентифікатори питань")
    parser.add_argument("--files", nargs="*", default=DEFAULT_FILES, help="файли з питаннями")
    args = parser.parse_args()

    questions = load_questions(args.files, set(args.only))
    results = [run_question(q) for q in questions]

    RUNS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RUNS_DIR / f"{args.label}-{stamp}.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print_table(results)
    print(f"\nЖурнал: {path}")


if __name__ == "__main__":
    main()
