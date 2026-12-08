"""Пошук за ключовими словами — точка порівняння для семантичного.

Той самий набір фрагментів, той самий формат влучень (`Hit`), ті самі
фільтри — інший спосіб ранжувати. Так сторінка показує обидва способи
поруч, а `compare/` вимірює, хто де програє.

Рішення, ухвалені тут:

* розбиття на слова: нижній регістр; апострофи прибираються, тож
  «звʼязок» і «зв'язок» дають одне слово; артикули на кшталт `OR-X2-BLK`
  ріжуться на `or`, `x2`, `blk` — і запит ріжеться так само;
* проста основа: перші 5 літер слова, якщо слово довше за 5. Це груба
  заміна стеммера: «повернути», «повернення», «повертаємо» дають
  «повер», «заряджається» і «заряд» — «заряд». Помилки є (наприклад,
  «заряд» і «зарядка» теж збігаються), але для колекції, де потрібні
  корені, цього досить. Вимикається `KEYWORD_STEM=off`;
* ранжування — BM25 (`rank_bm25`). Оцінка — не ймовірність і не
  косинус, її не можна порівнювати з семантичною напряму;
* фрагменти з нульовою оцінкою (жодного збігу) відсіюються, інакше
  пошук за словами віддавав би випадкові документи на будь-який запит.
"""

import os
import re
from dataclasses import dataclass, field

import numpy as np
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

from .documents import Chunk
from .index import DEFAULT_TOP_K, Hit, mask_for, select

load_dotenv()

STEM_MODE = os.getenv("KEYWORD_STEM", "prefix5").strip().lower()  # prefix5 | off
STEM_LEN = 5

# Службові слова, які не несуть змісту для пошуку. «не» навмисно лишено:
# «не тримає заряд» і «тримає заряд» — протилежні запити.
STOPWORDS = frozenset({
    "і", "й", "та", "а", "але", "що", "як", "чи", "в", "у", "на", "з", "із",
    "зі", "до", "для", "це", "є", "ви", "ми", "я", "мій", "моя", "або", "за",
    "по", "від", "при", "про", "же", "би", "б",
})

_APOSTROPHES = re.compile("['’ʼ`]")
_WORD = re.compile(r"\w+")


@dataclass
class KeywordIndex:
    """Індекс для пошуку за словами: фрагменти і BM25 поверх їхніх слів."""

    chunks: list[Chunk]
    extra: dict = field(default_factory=dict)


def tokenize(text: str) -> list[str]:
    """Розбити текст на слова для індексування й для запиту — однаково."""
    cleaned = _APOSTROPHES.sub("", text.lower())
    tokens: list[str] = []
    for word in _WORD.findall(cleaned):
        if word in STOPWORDS:
            continue
        if STEM_MODE == "prefix5" and len(word) > STEM_LEN:
            word = word[:STEM_LEN]
        tokens.append(word)
    return tokens


def build(chunks: list[Chunk]) -> KeywordIndex:
    """Зібрати BM25 з тих самих фрагментів, що й векторний індекс."""
    corpus = [tokenize(chunk.text) for chunk in chunks]
    if not any(corpus):
        raise ValueError("у колекції немає жодного слова для індексу")
    return KeywordIndex(chunks=list(chunks), extra={"bm25": BM25Okapi(corpus)})


def search(
    index: KeywordIndex,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
) -> list[Hit]:
    """Знайти фрагменти за словами запиту. Формат — як у векторного пошуку."""
    terms = tokenize(query)
    if not terms:
        return []
    scores = np.asarray(index.extra["bm25"].get_scores(terms), dtype=np.float64)
    mask = mask_for(index.chunks, filters) & (scores > 0)
    return select(index.chunks, scores, mask, top_k, threshold=None, per_document=True)
