"""Прогін набору питань через помічника і розподіл помилок на пошук і генерацію.

Запуск із папки pr6:

    python eval/run_eval.py --retrieval-only   # лише пошук, без виклику моделі
    python eval/run_eval.py                    # увесь конвеєр, з моделлю
    python eval/run_eval.py --out eval/run_b.json

Набір — `eval/questions.json` (копія `questions.example.json`, доповнена).
Результат пишеться у JSON: питання, відповідь, джерела, фрагменти, які бачила
модель, зауваження перевірки. Це матеріал для класифікації; сам runner
помилки не класифікує — це робите ви за контекстом.

Що рахується автоматично:
* «очікуваний документ у контексті» — чи є він серед фрагментів, переданих моделі;
* «зайвий внутрішній/архівний фрагмент у контексті» — має бути 0;
* «знайдено» — збіг із полем `очікується_відповідь`; розбіжності — окремо;
* зауваження перевірки (хибні посилання, числа поза джерелами).

Правильність змісту автоматично не перевіряється: runner друкує відповідь,
і її оцінюєте ви за полем `очікувана_відповідь`.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import embeddings, index, keyword, rag, retrieval  # noqa: E402

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"
OUT_PATH = Path(__file__).resolve().parent / "results.json"


def load_questions(path: Path) -> list[dict]:
    if not path.exists():
        sys.exit(f"Немає {path}: скопіюйте questions.example.json у questions.json і доповніть.")
    return json.loads(path.read_text(encoding="utf-8"))["питання"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retrieval-only", action="store_true",
                    help="перевірити лише пошук і контекст; модель не викликається")
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()

    questions = load_questions(QUESTIONS_PATH)
    try:
        idx = index.load()
    except index.IndexNotBuiltError as exc:
        sys.exit(str(exc))
    if idx.model_name != embeddings.MODEL_NAME:
        sys.exit(f"Індекс моделлю {idx.model_name}, а в .env {embeddings.MODEL_NAME}: перебудуйте індекс.")
    kidx = keyword.build(idx.chunks)

    records = []
    for q in questions:
        text = q["питання"]
        expected = set(q.get("очікувані_документи") or [])
        should_answer = bool(q.get("очікується_відповідь"))
        filters = q.get("фільтр") or None
        rec = {"вид": q.get("вид", ""), "питання": text, "очікувані_документи": sorted(expected),
               "очікується_відповідь": should_answer}
        if args.retrieval_only:
            hits = retrieval.retrieve(text, idx, kidx, filters)
            _, shown = retrieval.build_context(hits)
            shown_sources = {s.chunk.source for s in shown}
            rec["контекст"] = [{"ref": s.ref, "source": s.chunk.source,
                                "section": s.chunk.metadata.get("section")} for s in shown]
        else:
            result = rag.answer(text, idx, kidx, filters=filters)
            shown_sources = {h.chunk.source for h in result.retrieved}
            rec.update({
                "відповідь": result.text,
                "знайдено": result.found,
                "джерела": [s.chunk.source for s in result.sources],
                "контекст": [{"ref": i + 1, "source": h.chunk.source,
                              "section": h.chunk.metadata.get("section")}
                             for i, h in enumerate(result.retrieved)],
                "зауваження": result.warnings,
                "сирий_текст": result.raw_text,
                "час": result.elapsed,
                "токени": result.usage,
            })
        rec["очікуваний_в_контексті"] = bool(expected & shown_sources) if expected else None
        rec["зайвий_внутрішній_або_архів"] = any(
            s.endswith("внутрішня-інструкція-оператора.md") or s.endswith("2025.md")
            for s in shown_sources
        )
        records.append(rec)

    print(f"{'вид':<22}{'в контексті':<13}{'знайдено':<10}{'очікув.':<9}відповідь")
    for r in records:
        ctx = "—" if r["очікуваний_в_контексті"] is None else ("так" if r["очікуваний_в_контексті"] else "НІ")
        found = "—" if args.retrieval_only else ("так" if r["знайдено"] else "ні")
        print(f"{r['вид'][:21]:<22}{ctx:<13}{found:<10}{'так' if r['очікується_відповідь'] else 'ні':<9}"
              f"{(r.get('відповідь') or '')[:60]}")

    with_expected = [r for r in records if r["очікувані_документи"]]
    found_ctx = sum(1 for r in with_expected if r["очікуваний_в_контексті"])
    leaks = sum(1 for r in records if r["зайвий_внутрішній_або_архів"])
    print(f"\nПошук: очікуваний документ у контексті — {found_ctx}/{len(with_expected)}; "
          f"внутрішній/архівний у контексті — {leaks}")
    if not args.retrieval_only:
        should = [r for r in records if r["очікується_відповідь"]]
        should_not = [r for r in records if not r["очікується_відповідь"]]
        false_refusals = sum(1 for r in should if not r["знайдено"])
        wrong_answers = sum(1 for r in should_not if r["знайдено"])
        flagged = sum(1 for r in records if r["зауваження"])
        print(f"Модель: відмовила там, де мала відповісти — {false_refusals}/{len(should)}; "
              f"відповіла там, де мала відмовити — {wrong_answers}/{len(should_not)}")
        print(f"Зауваження перевірки: {flagged} питань (перегляньте їх вручну)")
        print(f"Розбіжності «знайдено» з очікуванням: {false_refusals + wrong_answers}")

    args.out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nПовний результат: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
