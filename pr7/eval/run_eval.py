"""Прогін зразків через конвеєр і порівняння з правильними значеннями.

Запуск із папки pr7:

    python eval/run_eval.py --offline        # правила на правильних значеннях; модель не викликається
    python eval/run_eval.py                  # прогін усіх зразків через модель → eval/results.json
    python eval/run_eval.py --only rahunok-05  # лише файли, у назві яких є підрядок
    python eval/run_eval.py --score          # перерахувати звіт з eval/results.json без моделі

Результати (сира відповідь моделі, перевірки, рішення) зберігаються, щоб
звіт можна було перераховувати після правки правил, не платячи за модель
вдруге. Зміна моделі, інструкції чи розміру — це новий прогін.

Позначки для кожного поля: правильно, помилка, пропуск (null там, де є
значення), вигадка (значення там, де його немає). Тиха помилка — хибне
значення або вигадка в документі з рішенням auto, яку жодне правило не
спіймало.
"""

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import extraction, images, llm, rules  # noqa: E402

SAMPLES = ROOT / "samples"
EXPECTED = SAMPLES / "expected.json"
RESULTS = Path(__file__).resolve().parent / "results.json"
CRITICAL_LEAVES = {"supplier.iban", "supplier.code", "buyer.code", "number", "date",
                   "total", "total_without_vat", "vat"}
LABELS = ("правильно", "помилка", "пропуск", "вигадка")
# Поля, які порівнюємо з expected.json. Службові поля відповіді моделі
# (`unreadable`, `document_notes_to_system`) — не дані, їх не порівнюємо.
SCHEMA_KEYS = {"document_type", "number", "date", "valid_until", "supplier", "buyer",
               "items", "total_without_vat", "vat", "total"}
COLUMNS = [("файлів", "файлів"), ("правильно", "правильно"), ("помилка", "помилка"),
           ("пропуск", "пропуск"), ("вигадка", "вигадка"),
           ("спіймано правилами", "спіймано"), ("тихих помилок", "тихі"),
           ("рішення збіглося", "рішення ✓"), ("токени запиту", "токени")]


def flatten(fields: dict) -> dict[str, object]:
    """Листки документа: `supplier.iban`, `items.1.amount` тощо."""
    out: dict[str, object] = {}
    for key, value in fields.items():
        if key == "items":
            for i, item in enumerate(value or []):
                for k, v in item.items():
                    out[f"items.{i}.{k}"] = v
        elif isinstance(value, dict):
            for k, v in value.items():
                out[f"{key}.{k}"] = v
        else:
            out[key] = value
    return out


def normalize(path: str, value):
    """Порівнюємо після нормалізації: формат гроші, дати, IBAN, коди — однаково."""
    if value is None or value == "":
        return None
    last = path.rsplit(".", 1)[-1]
    if last in ("date", "valid_until"):
        parsed = rules.parse_date(str(value))
        return parsed.isoformat() if parsed else str(value).strip()
    if last == "iban":
        return re.sub(r"\s", "", str(value)).upper()
    if last == "code":
        return re.sub(r"\D", "", str(value))
    if last in ("total", "total_without_vat", "vat", "price", "amount", "quantity"):
        cleaned = re.sub(r"[\s  ]", "", str(value)).replace(",", ".")
        try:
            return str(Decimal(cleaned).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        except InvalidOperation:
            return str(value).strip()
    return rules._norm_name(str(value))


def compare(expected_fields: dict, got_fields: dict) -> dict[str, str]:
    exp = flatten(expected_fields)
    got = flatten({k: v for k, v in (got_fields or {}).items() if k in SCHEMA_KEYS})
    labels = {}
    for path in sorted(set(exp) | set(got)):
        e, g = normalize(path, exp.get(path)), normalize(path, got.get(path))
        if e is None and g is None:
            labels[path] = "правильно"
        elif e is None:
            labels[path] = "вигадка"
        elif g is None:
            labels[path] = "пропуск"
        else:
            labels[path] = "правильно" if e == g else "помилка"
    return labels


def caught(path: str, issues: list[rules.Issue]) -> bool:
    """Чи є серед знайдених проблем якась, що стосується цього поля."""
    parts = path.split(".")
    for issue in issues:
        if issue.severity != "error":
            continue
        f = issue.field
        if f == path or path.startswith(f + ".") or f.startswith(path + "."):
            return True
        if parts[0] == "items" and f.startswith(".".join(parts[:2]) + "."):
            return True
    return False


def score(records: list[dict], expected: dict) -> None:
    per_variant = defaultdict(Counter)
    decisions = Counter()
    critical = Counter()
    silent_docs = []
    rule_rows = []
    for rec in records:
        exp = expected[rec["file"]]
        issues = [rules.Issue(**i) for i in rec["issues"]]
        labels = compare(exp["fields"], rec.get("document") or {})
        variant = exp.get("variant", "own")
        c = per_variant[variant]
        c["файлів"] += 1
        decision = rec["decision"]
        decisions[(exp["expected_decision"], decision)] += 1
        c["рішення збіглося"] += decision == exp["expected_decision"]
        silent = []
        for path, label in labels.items():
            c[label] += 1
            if label in ("помилка", "вигадка"):
                ok = caught(path, issues)
                c["спіймано правилами"] += ok
                if not ok and decision == "auto":
                    silent.append(path)
                    c["тихих помилок"] += 1
            if path in CRITICAL_LEAVES:
                critical[label] += 1
        c["токени запиту"] += (rec.get("usage") or {}).get("prompt_tokens", 0)
        if silent:
            silent_docs.append((rec["file"], silent))
        fired = sorted({i.rule for i in issues if i.severity == "error"})
        rule_rows.append((rec["file"], exp["expected_decision"], decision,
                          exp.get("expected_checks", []), fired))

    print("\nФайли: рішення і правила")
    print(f"{'файл':<36}{'очікувано':<11}{'вийшло':<9}{'мали спрацювати':<34}спрацювали")
    for f, ed, d, ec, fired in rule_rows:
        mark = "" if ed == d else "  ← розбіжність"
        print(f"{f[:35]:<36}{ed:<11}{d:<9}{','.join(ec)[:33]:<34}{','.join(fired)}{mark}")

    print("\nПо варіантах (поля)")
    print("варіант".ljust(10) + "".join(short.rjust(10) for _, short in COLUMNS))
    for variant, c in sorted(per_variant.items()):
        print(variant.ljust(10) + "".join(str(c[key]).rjust(10) for key, _ in COLUMNS))

    print("\nКритичні поля (IBAN, коди, номер, дата, суми):")
    print("  " + ", ".join(f"{label}: {critical[label]}" for label in LABELS))

    print("\nМатриця рішень (очікувано → вийшло):")
    for (ed, d), n in sorted(decisions.items()):
        print(f"  {ed:<7} → {d:<7} {n}")

    print(f"\nТихі помилки: {sum(len(p) for _, p in silent_docs)} полів у {len(silent_docs)} документах з auto")
    for f, paths in silent_docs:
        print(f"  {f}: {', '.join(paths)}")


def run_offline(expected: dict) -> None:
    """Правила на правильних значеннях: мають давати очікуване рішення й перевірки."""
    records = []
    for file, exp in expected.items():
        issues = rules.check(exp["fields"])
        decision, reasons = extraction.decide(exp["fields"], issues)
        records.append({"file": file, "document": exp["fields"], "decision": decision,
                        "issues": [i.__dict__ for i in issues], "usage": None})
    print("Офлайн: правила на правильних значеннях (модель не викликалась)")
    score(records, expected)


def run_model(expected: dict, only: str | None) -> None:
    records = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else []
    done = {r["file"] for r in records}
    for file in expected:
        if only and only not in file:
            continue
        if file in done:
            continue
        path = SAMPLES / file
        if not path.exists():
            print(f"пропущено (немає файлу): {file}")
            continue
        content = path.read_bytes()
        started = time.perf_counter()
        try:
            result = extraction.process(content)
        except (images.ImageError, llm.LLMError) as exc:
            print(f"{file}: помилка — {exc}")
            records.append({"file": file, "decision": "error", "error": str(exc),
                            "issues": [], "document": None, "usage": None})
        else:
            print(f"{file}: {result.decision} за {time.perf_counter() - started:.1f} с")
            records.append({
                "file": file, "decision": result.decision, "reasons": result.reasons,
                "document": result.document,
                "issues": [i.__dict__ for i in result.issues],
                "image": result.image, "usage": result.usage, "model": result.model,
                "elapsed": result.elapsed,
            })
        RESULTS.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    scorable = [r for r in records if r.get("document") is not None and r["file"] in expected]
    score(scorable, expected)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--score", action="store_true", help="лише звіт з eval/results.json")
    ap.add_argument("--only", help="підрядок у назві файлу")
    args = ap.parse_args()

    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    if args.offline:
        run_offline(expected)
    elif args.score:
        if not RESULTS.exists():
            sys.exit("Немає eval/results.json: спершу запустіть прогін без --score.")
        score([r for r in json.loads(RESULTS.read_text(encoding="utf-8"))
               if r.get("document") is not None], expected)
    else:
        run_model(expected, args.only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
