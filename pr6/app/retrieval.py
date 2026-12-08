"""Відбір фрагментів для моделі та збирання контексту.

Між пошуком із ПР5 і мовною моделлю стоїть шар, який вирішує, що саме
модель побачить. Тут ухвалено такі рішення:

* пошук гібридний: семантичний і за словами, їхні видачі зливаються
  методом Reciprocal Rank Fusion (RRF). RRF не потребує калібрувати оцінки
  двох способів одна проти одної — оцінки косинуса і BM25 непорівнянні;
* код накладає фільтри завжди: `audience = клієнти` і `status = чинний`.
  Запит зі сторінки не може їх змінити: внутрішній документ або архівна
  редакція, попросивши їх явно, дають 400, а не тихий витік;
* поріг ПР5 працює як ворота: якщо семантична оцінка найкращого фрагмента
  нижча за поріг, модель не викликається взагалі. Порожній поріг — ворота
  вимкнені (поки його не виведено);
* у контекст іде не більше `RAG_CONTEXT_CHUNKS` фрагментів, і не більше
  `RAG_MAX_PER_DOC` з одного документа — щоб два потрібні документи не
  витіснив один довгий;
* порядок у контексті — за спаданням злитої оцінки: найкраще влучення
  першим. Це можна переставити і перевірити на наборі питань;
* бюджет токенів: фрагменти додаються в порядку рангу, і щойно наступний
  не вміщується, додавання зупиняється. Не перескакуємо до нижчих: це
  зберігає порядок і робить відсікання передбачуваним.
"""

import math
import os
from dataclasses import dataclass

from dotenv import load_dotenv

from . import embeddings, index, keyword
from .documents import Chunk
from .index import Hit, SearchIndex
from .keyword import KeywordIndex

load_dotenv()

# Скільки фрагментів іде в контекст моделі й скільки токенів на них є.
CONTEXT_CHUNKS = int(os.getenv("RAG_CONTEXT_CHUNKS", "4"))
CONTEXT_BUDGET = int(os.getenv("RAG_CONTEXT_BUDGET", "1500"))
# Скільки кандидатів бере кожен спосіб пошуку перед злиттям.
SEARCH_K = int(os.getenv("RAG_SEARCH_K", "12"))
# Не більше стільки фрагментів з одного документа.
MAX_PER_DOC = int(os.getenv("RAG_MAX_PER_DOC", "2"))

RRF_K = 60  # стала RRF; стандартне значення з літератури
CHARS_PER_TOKEN = 2.5  # та сама груба оцінка, що в ПР4

PUBLIC_AUDIENCE = "клієнти"
ACTIVE_STATUS = "чинний"


class ForbiddenFilterError(ValueError):
    """Запит намагається дістати те, що помічник клієнтові не показує."""


@dataclass
class Source:
    """Джерело, показане моделі й користувачеві.

    `ref` — номер у контексті, на який модель посилається. `chunk` —
    фрагмент із метаданими. `score` — оцінка злиття, за якою відібрано.
    """

    ref: int
    chunk: Chunk
    score: float


def _enforced_filters(user_filters: dict | None) -> dict:
    """Фільтри, з якими йде пошук: очищені, з умовами коду.

    Якщо запит просить те, чого помічник не показує, — помилка, а не
    мовчазне ігнорування: клієнт має знати, що запит відхилено.
    """
    filters = {key: value for key, value in (user_filters or {}).items() if value}
    if filters.get("audience", PUBLIC_AUDIENCE) != PUBLIC_AUDIENCE:
        raise ForbiddenFilterError(
            f"помічник відповідає лише за документами для «{PUBLIC_AUDIENCE}»"
        )
    if filters.get("status", ACTIVE_STATUS) != ACTIVE_STATUS:
        raise ForbiddenFilterError("архівні редакції помічник не використовує")
    filters["audience"] = PUBLIC_AUDIENCE
    filters["status"] = ACTIVE_STATUS
    return filters


def _key(hit: Hit) -> tuple:
    return (hit.chunk.source, hit.chunk.metadata.get("chunk"))


def _fuse(rankings: list[list[Hit]]) -> list[Hit]:
    """RRF: кожен спосіб дає внесок 1/(RRF_K + ранг). Повертає Hit зі
    злитою оцінкою, за спаданням."""
    scores: dict[tuple, float] = {}
    first: dict[tuple, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            key = _key(hit)
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank)
            first.setdefault(key, hit)
    order = sorted(scores, key=lambda k: -scores[k])
    return [Hit(chunk=first[k].chunk, score=scores[k]) for k in order]


def _cap_per_document(hits: list[Hit], limit: int) -> list[Hit]:
    counts: dict[str, int] = {}
    kept: list[Hit] = []
    for hit in hits:
        n = counts.get(hit.chunk.source, 0)
        if n < limit:
            counts[hit.chunk.source] = n + 1
            kept.append(hit)
    return kept


def retrieve(
    query: str,
    index_: SearchIndex,
    keyword_index: KeywordIndex | None,
    filters: dict | None = None,
) -> list[Hit]:
    """Знайти фрагменти, які варто показати моделі.

    Порожній список — коректний результат: «у базі знань про це немає».
    Викликає `embeddings.embed_query`, тож може підняти
    `ModelUnavailableError`; несумісність індексу з моделлю — `IndexMismatchError`.
    """
    if index_.model_name != embeddings.MODEL_NAME:
        raise index.IndexMismatchError(
            f"індекс збудовано моделлю {index_.model_name}, а в .env {embeddings.MODEL_NAME}"
        )
    enforced = _enforced_filters(filters)
    semantic = index.search(
        index_, embeddings.embed_query(query), top_k=SEARCH_K,
        filters=enforced, threshold=None, per_document=False,
    )
    # Ворота: слабка семантична відповідь — модель не викликаємо.
    threshold = index.SIMILARITY_THRESHOLD
    if threshold is not None and (not semantic or semantic[0].score < threshold):
        return []
    lexical = keyword.search(keyword_index, query, top_k=SEARCH_K, filters=enforced)
    if not semantic and not lexical:
        return []
    fused = _fuse([semantic, lexical])
    return _cap_per_document(fused, MAX_PER_DOC)[:CONTEXT_CHUNKS]


def _tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def _marker(ref: int, chunk: Chunk) -> str:
    meta = chunk.metadata
    title = meta.get("title") or chunk.source
    section = meta.get("section") or ""
    updated = meta.get("updated") or "дата невідома"
    where = f"{title} › {section}" if section else title
    return f"[{ref}] {where} (редакція {updated})"


def build_context(hits: list[Hit], budget: int = CONTEXT_BUDGET) -> tuple[str, list[Source]]:
    """Зібрати контекст: кожен фрагмент — позначка й текст дослівно.

    Номери йдуть по порядку з 1. Фрагменти, що не вміщуються в `budget`,
    відкидаються разом з усім, що за ними в рангу.
    """
    blocks: list[str] = []
    sources: list[Source] = []
    used = 0
    for hit in hits:
        ref = len(sources) + 1
        block = f"{_marker(ref, hit.chunk)}\n{hit.chunk.text}"
        cost = _tokens(block)
        if used + cost > budget:
            break
        used += cost
        blocks.append(block)
        sources.append(Source(ref=ref, chunk=hit.chunk, score=hit.score))
    return "\n\n".join(blocks), sources
