"""Векторний індекс: зберігання векторів фрагментів і пошук найближчих.

Індекс — це вектори всіх фрагментів, самі фрагменти з метаданими і назва
моделі, якою вектори отримано. Збудований командою `ingest.py`, він
зберігається на диску; застосунок при старті лише читає його.

Рішення, ухвалені тут:

* міра схожості — косинусна; вектори нормалізовано, тож оцінка — це
  скалярний добуток. Пошук — перебір усіх векторів: для кількох сотень
  фрагментів це мілісекунди, бібліотека наближеного пошуку зайва;
* фільтр за метаданими застосовується ДО ранжування: спочатку відсіюємо
  фрагменти, що не пройшли фільтр, потім беремо top-k. Інакше фільтр,
  застосований після top-k, міг би повернути менше результатів, ніж є
  релевантних у відфільтрованій частині колекції;
* у видачі — не більше одного фрагмента на документ (найкращого).
  Інакше один довгий документ із п'ятьма схожими фрагментами витісняє
  решту колекції з top-k;
* поріг відсікає результати з оцінкою нижче за нього. Значення в
  `.env` порожнє: поріг має виводитися з власних запитів, а не
  вигадуватися (див. `compare/README.md`).
"""

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from .documents import Chunk

load_dotenv()

INDEX_DIR = Path(__file__).parent.parent / "index"
FORMAT_VERSION = 1

DEFAULT_TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))
_threshold = os.getenv("SIMILARITY_THRESHOLD", "").strip()
SIMILARITY_THRESHOLD: float | None = float(_threshold) if _threshold else None


class IndexNotBuiltError(RuntimeError):
    """Індексу немає або він пошкоджений чи застарілого формату."""


class UnknownFilterError(ValueError):
    """Фільтр називає поле, якого немає в метаданих жодного фрагмента."""


class IndexMismatchError(ValueError):
    """Вектор запиту не відповідає індексу (інша розмірність моделі)."""


@dataclass
class Hit:
    """Одне влучення пошуку: фрагмент і оцінка його схожості із запитом."""

    chunk: Chunk
    score: float


@dataclass
class SearchIndex:
    """Індекс у памʼяті.

    `vectors` — масив (кількість фрагментів × розмірність); рядок i
    відповідає `chunks[i]`. `model_name` — модель, якою отримано вектори.
    """

    chunks: list[Chunk]
    vectors: np.ndarray
    model_name: str
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.chunks)


def matches(chunk: Chunk, filters: dict) -> bool:
    """Чи проходить фрагмент усі умови фільтра (точний збіг рядків)."""
    return all(str(chunk.metadata.get(key, "")) == str(value)
               for key, value in filters.items())


def check_filters(chunks: list[Chunk], filters: dict) -> None:
    """Перевірити, що всі поля фільтра є в метаданих колекції.

    Невідоме поле — помилка запиту, а не «нічого не знайдено»: інакше
    опечатка в назві поля мовчки віддала б порожню видачу.
    """
    known = {key for chunk in chunks for key in chunk.metadata}
    unknown = sorted(set(filters) - known)
    if unknown:
        raise UnknownFilterError(
            f"немає поля фільтра: {', '.join(unknown)}; "
            f"доступні: {', '.join(sorted(known))}"
        )


def mask_for(chunks: list[Chunk], filters: dict | None) -> np.ndarray:
    """Булева маска: які фрагменти проходять фільтр."""
    if not filters:
        return np.ones(len(chunks), dtype=bool)
    check_filters(chunks, filters)
    return np.array([matches(chunk, filters) for chunk in chunks], dtype=bool)


def select(
    chunks: list[Chunk],
    scores: np.ndarray,
    mask: np.ndarray,
    top_k: int,
    threshold: float | None = None,
    per_document: bool = True,
) -> list[Hit]:
    """Спільне ранжування для семантичного і пошуку за словами.

    Бере фрагменти з `mask`, сортує за спаданням `scores`, відрізає
    нижче за `threshold` і залишає найкращий фрагмент кожного документа.
    """
    if top_k < 1:
        raise ValueError("top_k має бути щонайменше 1")
    hits: list[Hit] = []
    seen: set[str] = set()
    for i in np.argsort(-scores, kind="stable"):
        score = float(scores[i])
        if threshold is not None and score < threshold:
            break  # сортовано за спаданням: нижче порога не буде нічого
        if not mask[i]:
            continue
        source = chunks[i].source
        if per_document and source in seen:
            continue
        seen.add(source)
        hits.append(Hit(chunk=chunks[i], score=score))
        if len(hits) == top_k:
            break
    return hits


def build(chunks: list[Chunk], vectors: np.ndarray, model_name: str) -> SearchIndex:
    """Зібрати індекс: перевірити відповідність векторів фрагментам і
    нормалізувати вектори для косинусної схожості."""
    if not chunks:
        raise ValueError("немає фрагментів для індексу")
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError(
            f"векторів {vectors.shape[0] if vectors.ndim else 0}, "
            f"а фрагментів {len(chunks)}: мають збігатися"
        )
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("є нульовий вектор — модель не закодувала фрагмент")
    return SearchIndex(
        chunks=list(chunks),
        vectors=vectors / norms,
        model_name=model_name,
        extra={"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
    )


def save(index: SearchIndex, path: Path = INDEX_DIR) -> None:
    """Зберегти індекс: вектори в `.npy`, фрагменти в JSON, метадані з
    назвою моделі — у `meta.json`."""
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "vectors.npy", index.vectors)
    records = [{"text": c.text, "source": c.source, "metadata": c.metadata}
               for c in index.chunks]
    (path / "chunks.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    meta = {
        "format": FORMAT_VERSION,
        "model_name": index.model_name,
        "count": len(index),
        "dim": int(index.vectors.shape[1]),
        **index.extra,
    }
    (path / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load(path: Path = INDEX_DIR) -> SearchIndex:
    """Прочитати індекс із диска або підняти `IndexNotBuiltError` з
    поясненням, що робити."""
    meta_path = path / "meta.json"
    if not meta_path.exists():
        raise IndexNotBuiltError(f"індекс не знайдено в {path}: виконайте python ingest.py")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("format") != FORMAT_VERSION:
        raise IndexNotBuiltError("формат індексу застарів: перебудуйте його (python ingest.py)")
    vectors = np.load(path / "vectors.npy")
    records = json.loads((path / "chunks.json").read_text(encoding="utf-8"))
    chunks = [Chunk(text=r["text"], source=r["source"], metadata=r["metadata"]) for r in records]
    if len(chunks) != meta["count"] or len(chunks) != vectors.shape[0]:
        raise IndexNotBuiltError("індекс пошкоджено: кількості не збігаються, перебудуйте його")
    extra = {k: v for k, v in meta.items() if k not in {"format", "model_name", "count", "dim"}}
    return SearchIndex(chunks=chunks, vectors=vectors, model_name=meta["model_name"], extra=extra)


def search(
    index: SearchIndex,
    query_vector: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
    threshold: float | None = SIMILARITY_THRESHOLD,
    per_document: bool = True,
) -> list[Hit]:
    """Знайти фрагменти, найближчі до вектора запиту.

    Порядок: фільтр (маска) → косинусна схожість → поріг → один фрагмент
    на документ → top-k. Оцінка у влученні — та сама косинусна схожість.
    """
    query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    if query.shape[0] != index.vectors.shape[1]:
        raise IndexMismatchError(
            f"вектор запиту має розмірність {query.shape[0]}, "
            f"індекс — {index.vectors.shape[1]}: перебудуйте індекс"
        )
    norm = np.linalg.norm(query)
    if norm == 0:
        return []
    scores = index.vectors @ (query / norm)
    mask = mask_for(index.chunks, filters)
    return select(index.chunks, scores, mask, top_k, threshold, per_document)
