"""Порівняння результатів детектора з expected.json.

Скрипт не вирішує за вас, яка це помилка: він показує розбіжності за
класами, а тип помилки (пропуск, хибне спрацювання, неправильний клас, дубль)
визначаєте ви — див. eval/README.md.

Запуск із папки pr2:

    python eval/run_eval.py                       # поріг 0.25
    python eval/run_eval.py --threshold 0.5       # інший поріг
    python eval/run_eval.py --sweep 0.1,0.25,0.5  # як поріг змінює картину

Порівняння ведеться за кількістю обʼєктів кожного класу на зображенні, а не
за рамками. Це грубо: дві рамки одного класу в різних місцях дають збіг.
Для початкового аналізу помилок цього достатньо.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PR2 = Path(__file__).resolve().parent.parent
EVAL_DIR = PR2 / "eval"
sys.path.insert(0, str(PR2))

from app import detector  # noqa: E402


def load_expected() -> list[dict]:
    path = EVAL_DIR / "expected.json"
    if not path.exists():
        sys.exit(
            "Немає eval/expected.json. Скопіюйте expected.example.json, "
            "замініть зображення й очікування своїми."
        )
    return json.loads(path.read_text(encoding="utf-8"))["images"]


def run_one(item: dict, threshold: float) -> dict | None:
    """Прогнати детектор на одному зображенні з набору.

    Повертає результат детекції або None, якщо файлу немає. Для відсутнього
    файлу не вигадуємо «знайдено»: елемент просто не береться до підсумків.
    """
    image_path = EVAL_DIR / item["file"]
    if not image_path.exists():
        return None
    return detector.detect(image_path.read_bytes(), confidence=threshold)


def compare(expected: Counter, predicted: Counter) -> tuple[Counter, Counter]:
    """Повернути (пропущені, зайві) як різницю кількостей за класами."""
    missing = expected - predicted
    extra = predicted - expected
    return missing, extra


def fmt(counter: Counter) -> str:
    if not counter:
        return "—"
    return ", ".join(f"{cls} ×{n}" for cls, n in sorted(counter.items()))


def report(threshold: float, items: list[dict], verbose: bool) -> None:
    print(f"\n=== поріг {threshold} ===")
    total_expected = total_predicted = total_matched = 0
    for item in items:
        result = run_one(item, threshold)
        if result is None:
            print(f"\n{item['file']}: файлу немає в eval/ — пропущено")
            continue

        expected = Counter(item["expected"])
        predicted = Counter(d["class"] for d in result["detections"])
        missing, extra = compare(expected, predicted)

        matched = sum((expected & predicted).values())
        total_expected += sum(expected.values())
        total_predicted += sum(predicted.values())
        total_matched += matched

        print(f"\n{item['file']} · {result['inference_ms']} мс")
        if verbose:
            print(f"  очікували:  {fmt(expected)}")
            print(f"  знайшли:    {fmt(predicted)}")
        print(f"  пропущено:  {fmt(missing)}")
        print(f"  зайві:      {fmt(extra)}")

    precision = total_matched / total_predicted if total_predicted else 0.0
    recall = total_matched / total_expected if total_expected else 0.0
    print(
        f"\nУсього: очікувано {total_expected}, знайдено {total_predicted}, "
        f"збіглося {total_matched}"
    )
    print(f"Грубо за кількістю: precision {precision:.2f}, recall {recall:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Оцінювання детектора на власному наборі.")
    parser.add_argument("--threshold", type=float, default=detector.DEFAULT_CONFIDENCE)
    parser.add_argument(
        "--sweep",
        help="список порогів через кому, наприклад 0.1,0.25,0.5",
    )
    parser.add_argument("--quiet", action="store_true", help="не виводити очікуване й знайдене")
    args = parser.parse_args()

    items = load_expected()
    if args.sweep:
        for raw in args.sweep.split(","):
            report(float(raw), items, verbose=not args.quiet)
    else:
        report(args.threshold, items, verbose=not args.quiet)


if __name__ == "__main__":
    main()
