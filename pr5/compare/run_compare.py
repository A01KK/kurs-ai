"""Порівняння семантичного пошуку з пошуком за словами на власному наборі.

Запуск із папки pr5:

    python compare/run_compare.py                  # обидва способи
    python compare/run_compare.py --mode keyword   # без моделі й без індексу
    python compare/run_compare.py --with-filters   # застосувати поля «фільтр»
    python compare/run_compare.py --top-k 5

Набір — `compare/queries.json` (копія `queries.example.json`, доповнена
вами). Для кожного запиту вказано очікуваний документ; рахуємо позицію
правильного документа у видачі (на рівні документа, не фрагмента) і зводимо
hit@1 та hit@3.

Пошук за словами запускається без моделі і без індексу: фрагменти беруться
з `docs/` напряму. Семантичний потребує збудованого індексу й моделі.

Поріг: скрипт виводить лише підказку з власних вимірів (найменша оцінка
правильної першої відповіді проти найбільшої оцінки запиту поза колекцією).
Вибирати поріг вам — за цими числами і з урахуванням розміру вибірки.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import documents, embeddings, index, keyword  # noqa: E402

QUERIES_PATH = Path(__file__).resolve().parent / "queries.json"


def load_queries(path: Path) -> list[dict]:
    if not path.exists():
        sys.exit(f"Немає {path}: скопіюйте queries.example.json у queries.json і доповніть.")
    return json.loads(path.read_text(encoding="utf-8"))["запити"]


def rank_of(hits: list, expected: str) -> int | None:
    """Позиція очікуваного документа у видачі (1-based), або None.

    Влучення вже одне на документ, тож позиція — це позиція документа.
    """
    for position, hit in enumerate(hits, start=1):
        if hit.chunk.source == expected:
            return position
    return None


def top_score(hits: list) -> float | None:
    return hits[0].score if hits else None


def fmt(value, digits=3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["both", "semantic", "keyword"], default="both")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--with-filters", action="store_true",
                    help="застосувати поле «фільтр» із набору")
    args = ap.parse_args()

    queries = load_queries(QUERIES_PATH)
    want_semantic = args.mode in ("both", "semantic")
    want_keyword = args.mode in ("both", "keyword")

    idx = None
    if want_semantic:
        try:
            idx = index.load()
        except index.IndexNotBuiltError as exc:
            sys.exit(f"Семантичний пошук неможливий: {exc}")
        if idx.model_name != embeddings.MODEL_NAME:
            sys.exit(f"Індекс моделлю {idx.model_name}, а в .env {embeddings.MODEL_NAME}: "
                     "перебудуйте індекс.")

    chunks = idx.chunks if idx is not None else documents.load_chunks()
    kidx = keyword.build(chunks) if want_keyword else None

    rows = []
    for q in queries:
        text = q["запит"]
        expected = q.get("очікуваний_документ") or ""
        filters = q.get("фільтр") if args.with_filters else None
        filters = filters or None
        row = {"вид": q.get("вид", ""), "запит": text, "expected": expected,
               "sem_rank": None, "sem_top": None, "sem_ms": None,
               "kw_rank": None, "kw_top": None, "kw_ms": None}
        if want_semantic:
            started = time.perf_counter()
            vector = embeddings.embed_query(text)
            hits = index.search(idx, vector, top_k=args.top_k, filters=filters, threshold=None)
            row["sem_ms"] = (time.perf_counter() - started) * 1000
            row["sem_hits"] = hits
            row["sem_rank"] = rank_of(hits, expected) if expected else None
            row["sem_top"] = top_score(hits)
        if want_keyword:
            started = time.perf_counter()
            hits = keyword.search(kidx, text, top_k=args.top_k, filters=filters)
            row["kw_ms"] = (time.perf_counter() - started) * 1000
            row["kw_hits"] = hits
            row["kw_rank"] = rank_of(hits, expected) if expected else None
            row["kw_top"] = top_score(hits)
        rows.append(row)

    print(f"{'вид':<16}{'запит':<30}{'семант.':>9}{'top1':>8}{'ключ.':>9}{'top1':>8}  очікуваний")
    for r in rows:
        sem = "—" if not want_semantic else ("немає" if r["expected"] and r["sem_rank"] is None
                                             else ("—" if not r["expected"] else str(r["sem_rank"])))
        kw = "—" if not want_keyword else ("немає" if r["expected"] and r["kw_rank"] is None
                                           else ("—" if not r["expected"] else str(r["kw_rank"])))
        print(f"{r['вид'][:15]:<16}{r['запит'][:29]:<30}{sem:>9}{fmt(r['sem_top']):>8}"
              f"{kw:>9}{fmt(r['kw_top'], 2):>8}  {r['expected'] or '(поза колекцією)'}")

    answerable = [r for r in rows if r["expected"]]
    out_of = [r for r in rows if not r["expected"]]
    print(f"\nЗапитів із відповіддю в колекції: {len(answerable)}; поза колекцією: {len(out_of)}")
    for label, key in (("семантичний", "sem_rank"), ("за словами", "kw_rank")):
        if (label == "семантичний" and not want_semantic) or (label != "семантичний" and not want_keyword):
            continue
        h1 = sum(1 for r in answerable if r[key] is not None and r[key] <= 1)
        h3 = sum(1 for r in answerable if r[key] is not None and r[key] <= 3)
        print(f"  {label:<12} hit@1 = {h1}/{len(answerable)}, hit@3 = {h3}/{len(answerable)}")

    if want_semantic:
        correct = [r["sem_top"] for r in answerable if r["sem_rank"] == 1]
        out_tops = [r["sem_top"] for r in out_of if r["sem_top"] is not None]
        print("\nПідказка до порога (лише з вашого набору, вибірка мала):")
        if correct and out_tops:
            lo_correct, hi_out = min(correct), max(out_tops)
            if hi_out < lo_correct:
                print(f"  правильні перші відповіді мають оцінку ≥ {lo_correct:.3f}, "
                      f"запити поза колекцією ≤ {hi_out:.3f}.")
                print(f"  Поріг між ними, наприклад {(lo_correct + hi_out) / 2:.3f}. Вирішуєте ви.")
            else:
                print(f"  діапазони перекриваються: найменша правильна {lo_correct:.3f}, "
                      f"найбільша поза колекцією {hi_out:.3f}. Одним порогом їх не розділити.")
        else:
            print("  недостатньо даних: потрібні правильні відповіді на першій позиції і запити поза колекцією.")

    print("\nЧасу семантичний (з кодуванням запиту): "
          + (f"{sum(r['sem_ms'] for r in rows) / len(rows):.1f} мс у середньому"
             if want_semantic and rows else "—"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
