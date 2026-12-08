"""Конвеєр відповіді за базою знань: від питання до відповіді з джерелами.

Послідовність: знайти (`retrieval.retrieve`) → зібрати контекст
(`retrieval.build_context`) → спитати модель (`llm.ask`) → перевірити
кодом → скласти `Answer`. Модулі одне про одного не знають: пошук — про
модель ні, модель — про індекс ні; тут вони зʼєднуються.

Рішення, ухвалені тут:

* порожній пошук → модель не викликаємо; відповідь «у базі немає» задана
  кодом. Це дешевше і не залежить від настрою моделі;
* полю `found` від моделі не довіряємо. Відповідь вважається знайденою,
  лише якщо: (а) модель сказала `found=true`; (б) є хоча б одне джерело;
  (в) усі номери джерел і всі `[n]` у тексті існують серед показаних
  фрагментів. Інакше — `found=false` і безпечний текст;
* за `found=false` показуємо стандартну відповідь, а не текст моделі:
  текст моделі, який каже «немає», може містити вигадане;
* за `found=true` перевіряємо числа: число з відповіді, якого немає в
  жодному показаному фрагменті, не блокує відповідь, але додається в
  `warnings` — сторінка покаже позначку «перевірте у джерелі»;
* у `sources` — лише ті фрагменти, на які модель послалася; у `retrieved` —
  усе, що бачила модель (для налагодження);
* час пошуку і генерації рахуємо окремо.
"""

import re
from dataclasses import dataclass, field
from time import perf_counter

from . import llm, retrieval
from .index import Hit, SearchIndex
from .keyword import KeywordIndex
from .retrieval import Source

NO_INFO_TEXT = (
    "У базі знань магазину «Сузірʼя» на це питання відповіді немає. "
    "Уточніть питання або зверніться до оператора."
)
UNVERIFIED_TEXT = (
    "Не вдалося перевірити відповідь за джерелами, тож показувати її не можна. "
    "Зверніться до оператора."
)

_CITE = re.compile(r"\[(\d+)\]")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


@dataclass
class Answer:
    """Результат конвеєра — те, з чим працює веб-рівень.

    `text` — відповідь для клієнта, вже перевірена. `found` — перевірене
    твердження про відповідь у базі. `sources` — джерела, на які посилається
    відповідь. `retrieved` — фрагменти, які бачила модель. `warnings` —
    зауваження перевірки. `raw_text` — сирий текст моделі, для налагодження.
    """

    text: str
    found: bool
    sources: list[Source] = field(default_factory=list)
    retrieved: list[Hit] = field(default_factory=list)
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None
    warnings: list[str] = field(default_factory=list)
    raw_text: str | None = None


def _norm_number(token: str) -> str:
    return token.replace(",", ".")


def _numbers_in(text: str) -> set[str]:
    return {_norm_number(n) for n in _NUMBER.findall(text)}


def answer(
    question: str,
    index_: SearchIndex,
    keyword_index: KeywordIndex | None,
    filters: dict | None = None,
) -> Answer:
    """Відповісти на питання за базою знань.

    Помилки (`ForbiddenFilterError`, `UnknownFilterError`, `LLMError`,
    `ModelUnavailableError`, `IndexMismatchError`) не ловляться тут — їх
    перетворює на HTTP-статуси веб-рівень.
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("порожнє питання")
    started = perf_counter()

    hits = retrieval.retrieve(question, index_, keyword_index, filters)
    elapsed = {"retrieval": perf_counter() - started, "generation": 0.0}

    if not hits:
        return _finish(NO_INFO_TEXT, False, elapsed, started)

    context, shown = retrieval.build_context(hits)
    if not shown:
        return _finish(NO_INFO_TEXT, False, elapsed, started,
                       warnings=["найкращий фрагмент не вміщується в бюджет контексту"])

    result = llm.ask(question, context)
    elapsed["generation"] = result["elapsed"]
    data = result["data"]
    raw_text = result["raw"]
    shown_refs = {s.ref for s in shown}
    retrieved = [Hit(chunk=s.chunk, score=s.score) for s in shown]
    text = data["answer"].strip()
    cited = sorted(set(data["sources"]))
    warnings: list[str] = []

    if not data["found"]:
        return _finish(NO_INFO_TEXT, False, elapsed, started, retrieved=retrieved,
                       model=result["model"], usage=result["usage"],
                       raw_text=raw_text, warnings=warnings)

    bad_cited = [r for r in cited if r not in shown_refs]
    bad_in_text = sorted({int(n) for n in _CITE.findall(text)} - shown_refs)
    if bad_cited or bad_in_text:
        warnings.append(f"посилання на фрагменти, яких модель не бачила: "
                        f"{sorted(set(bad_cited) | set(bad_in_text))}")
    if not cited:
        warnings.append("модель сказала «знайдено», але не назвала жодного джерела")
    if bad_cited or bad_in_text or not cited or not text:
        return _finish(UNVERIFIED_TEXT, False, elapsed, started, retrieved=retrieved,
                       model=result["model"], usage=result["usage"],
                       raw_text=raw_text, warnings=warnings)

    context_numbers = set()
    for s in shown:
        context_numbers |= _numbers_in(s.chunk.text)
    body = _CITE.sub("", text)
    missing = sorted(_numbers_in(body) - context_numbers)
    if missing:
        warnings.append(f"числа, яких немає в процитованих фрагментах: {missing}")

    sources = [s for s in shown if s.ref in cited]
    return _finish(text, True, elapsed, started, sources=sources, retrieved=retrieved,
                   model=result["model"], usage=result["usage"],
                   raw_text=raw_text, warnings=warnings)


def _finish(text, found, elapsed, started, *, sources=None, retrieved=None, model=None,
            usage=None, raw_text=None, warnings=None) -> Answer:
    elapsed["total"] = perf_counter() - started
    return Answer(
        text=text,
        found=found,
        sources=sources or [],
        retrieved=retrieved or [],
        model=model,
        elapsed=elapsed,
        usage=usage,
        warnings=warnings or [],
        raw_text=raw_text,
    )
