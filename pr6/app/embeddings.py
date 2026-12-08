"""Модуль ембедінгів: єдине місце застосунку, яке знає, яка модель
перетворює текст на вектор і як її викликати.

Індекс (`app/index.py`) і веб-рівень (`app/main.py`) отримують звідси
готові вектори й не знають, локальна це модель чи API. Змінивши модель
в `.env`, треба перебудувати індекс: вектори різних моделей непорівнянні,
і застосунок це перевіряє.

Рішення, ухвалені тут:

* модель — `intfloat/multilingual-e5-small`: багатомовна, 384 виміри,
  невелика (кілька сотень мегабайт), на CPU кодує сотні фрагментів за
  секунди; вхід обрізається приблизно на 512 токенах;
* моделі сімейства e5 вимагають префіксів: запит кодується з
  `query: `, фрагмент — з `passage: `. Для інших моделей префікси
  вимикаються (`EMBEDDING_PREFIXES=auto`);
* вектори нормалізуються тут, тож косинусна схожість — просте скалярне
  добуток;
* фрагменти кодуються пакетами по `EMBEDDING_BATCH` штук; модель
  вантажиться один раз (`lru_cache`), а не на кожен запит.
"""

import os
from functools import lru_cache

import numpy as np
from dotenv import load_dotenv

load_dotenv()

# Назва моделі. Для локальної моделі — ідентифікатор на Hugging Face Hub.
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
# `auto` — префікси для e5, інакше без них; `on` / `off` — примусово.
_PREFIX_MODE = os.getenv("EMBEDDING_PREFIXES", "auto").strip().lower()
BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH", "32"))


class ModelUnavailableError(RuntimeError):
    """Модель не вдалося завантажити: немає пакета, мережі чи кешу."""


def _prefixes() -> tuple[str, str]:
    is_e5 = "e5" in MODEL_NAME.lower()
    if _PREFIX_MODE == "off" or (_PREFIX_MODE == "auto" and not is_e5):
        return "", ""
    return "query: ", "passage: "


QUERY_PREFIX, PASSAGE_PREFIX = _prefixes()


@lru_cache(maxsize=1)
def get_model():
    """Повернути готову локальну модель. Створюється один раз.

    Імпорт sentence_transformers — тут, а не на початку файлу: без пакета
    застосунок усе одно стартує, а семантичний пошук відповідає зрозумілою
    помилкою. Перший запуск завантажує модель із мережі.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ModelUnavailableError(
            "не встановлено sentence-transformers: pip install -r requirements.txt"
        ) from exc
    try:
        return SentenceTransformer(MODEL_NAME)
    except Exception as exc:  # noqa: BLE001 — мережа, кеш, назва моделі
        raise ModelUnavailableError(
            f"модель {MODEL_NAME} не завантажилася: {exc}"
        ) from exc


def _encode(texts: list[str]) -> np.ndarray:
    """Закодувати тексти (уже з префіксами) у нормалізовані вектори."""
    vectors = get_model().encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def embed_passages(texts: list[str]) -> np.ndarray:
    """Вектори фрагментів: масив (кількість текстів × розмірність)."""
    if not texts:
        raise ValueError("немає текстів для кодування")
    return _encode([PASSAGE_PREFIX + text for text in texts])


def embed_query(text: str) -> np.ndarray:
    """Вектор запиту: одномірний масив тієї самої розмірності."""
    return _encode([QUERY_PREFIX + text])[0]
