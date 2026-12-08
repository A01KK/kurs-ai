"""Колекція документів: читання, метадані, поділ на фрагменти.

Це єдине місце, яке знає, як влаштовані файли в `docs/`: де в них
метадані, як розмічено текст, за якими межами його ділити. Решта
застосунку працює з готовими фрагментами (`Chunk`) і не читає файлів.

Розбір блоку метаданих — формат файлів. Поділ на фрагменти — рішення
цього застосунку: розмір, межі, перекриття і те, що саме потрапляє в
кожен фрагмент (див. `split`).
"""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DOCS_DIR = Path(__file__).parent.parent / "docs"

# Параметри поділу — відправна точка, а не рекомендація. У чому їх
# рахувати (символи, слова, токени моделі) і як застосовувати, коли
# ділите за заголовками, — ваше рішення.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))


@dataclass
class Chunk:
    """Фрагмент документа — одиниця індексування й пошуку.

    `text` — те, що перетворюється на вектор і показується в результатах.
    `source` — імʼя файлу, з якого взято фрагмент.
    `metadata` — поля з блоку метаданих файлу (title, category, product,
    audience, updated, status) плюс те, що ви вирішите додати самі:
    заголовок розділу, порядковий номер фрагмента, позицію в документі.
    Фільтри пошуку працюють саме з цим словником.
    """

    text: str
    source: str
    metadata: dict = field(default_factory=dict)


def parse_front_matter(raw: str) -> tuple[dict, str]:
    """Відокремити блок метаданих від тексту документа.

    Блок — рядки `ключ: значення` між двома рядками `---` на початку
    файлу. Повертає словник метаданих і решту тексту. Порожні значення
    (`product:` без нічого) стають порожнім рядком. Якщо блоку немає —
    порожній словник і текст як є.
    """
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw
    metadata: dict = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            body = "\n".join(lines[i + 1:]).lstrip("\n")
            return metadata, body
        if ":" in line:
            key, _, value = line.partition(":")
            metadata[key.strip()] = value.strip()
    return {}, raw


def load_documents(docs_dir: Path = DOCS_DIR) -> list[tuple[str, dict, str]]:
    """Прочитати всі документи колекції.

    Повертає список трійок (імʼя файлу, метадані, текст) для кожного
    `*.md` у папці, крім `README.md` — він описує колекцію, а не є її
    частиною. Порядок — за іменем файлу, щоб індекс будувався однаково
    від запуску до запуску.
    """
    documents = []
    for path in sorted(docs_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        metadata, body = parse_front_matter(path.read_text(encoding="utf-8"))
        documents.append((path.name, metadata, body))
    return documents


CHUNK_HEADER = os.getenv("CHUNK_HEADER", "1") == "1"


def _sections(body: str, title: str) -> list[tuple[str, str]]:
    """Розбити текст на розділи за заголовками `## `. Заголовок `# ` (назва
    документа) пропускаємо — назву ми й так знаємо з метаданих."""
    sections: list[tuple[str, str]] = []
    heading, lines = title, []
    for line in body.splitlines():
        if line.startswith("# ") and not lines and not sections:
            continue
        if line.startswith("## "):
            text = "\n".join(lines).strip()
            if text:
                sections.append((heading, text))
            heading, lines = line[3:].strip(), []
        else:
            lines.append(line)
    text = "\n".join(lines).strip()
    if text:
        sections.append((heading, text))
    return sections


def _blocks(text: str) -> list[str]:
    """Абзаци, таблиці й списки — суцільні блоки, розділені порожнім рядком.
    Пункти списку і рядки таблиці порожніх рядків між собою не мають,
    тож вони лишаються разом."""
    return [b.strip("\n") for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]


def _pack_lines(lines: list[str], limit: int, prefix: list[str] | None = None) -> list[str]:
    """Жадібно скласти рядки в шматки не довші за limit; рядок, довший за
    limit, ріжемо по символах. prefix (заголовок таблиці) додається до
    кожного шматка."""
    prefix = prefix or []
    pieces, current = [], []
    base = sum(len(x) + 1 for x in prefix)
    for line in lines:
        while len(line) > limit - base:
            cut = max(1, limit - base)
            if current:
                pieces.append("\n".join(prefix + current))
                current = []
            pieces.append("\n".join(prefix + [line[:cut]]))
            line = line[cut:]
        size = sum(len(x) + 1 for x in current) + len(line) + 1
        if current and base + size > limit:
            pieces.append("\n".join(prefix + current))
            current = []
        current.append(line)
    if current:
        pieces.append("\n".join(prefix + current))
    return pieces


def _split_oversized(block: str, limit: int) -> list[str]:
    """Великий блок ріжемо. Таблиця — ні: рядок без заголовка і сусідніх
    рядків («сервіс у Харкові») втрачає сенс, а таблиця в межах кількох
    сотень символів уміщується у вхід моделі цілком. Список і абзац ріжемо
    по рядках, пункт не розриваємо, якщо він влазить."""
    if len(block) <= limit:
        return [block]
    lines = block.split("\n")
    if lines[0].startswith("|"):
        return [block]
    return _pack_lines(lines, limit)


def split(text: str, source: str, metadata: dict) -> list[Chunk]:
    """Поділити текст документа на фрагменти.

    Рішення, ухвалені тут, від яких залежить якість пошуку:

    * за якими межами ділити — за заголовками розділів, за абзацами, за
      фіксованою кількістю символів чи токенів, чи комбінуючи;
    * якого розміру фрагмент і чи потрібне перекриття між сусідніми;
    * що класти в текст фрагмента, крім самого уривка: назву документа,
      заголовок розділу — те, без чого уривок «Утримуйте кнопку 10
      секунд» не каже, про який пристрій ідеться;
    * що класти в метадані фрагмента понад метадані документа.

    Ухвалено: ділимо за розділами «## », у межах розділу — за порожніми
    рядками; таблиця і блок коду не ріжуться; розмір — CHUNK_SIZE символів;
    перекриття — CHUNK_OVERLAP символів останніх абзаців; у текст кожного
    фрагмента додається «назва — розділ», щоб уривок був зрозумілий окремо.

    Модель ембедінгів має обмеження на довжину входу (у картці моделі);
    усе, що довше, вона мовчки обріже.
    """
    title = str(metadata.get("title") or Path(source).stem)
    chunks: list[Chunk] = []

    def emit(blocks: list[str], section: str) -> None:
        body = "\n\n".join(blocks)
        text = f"{title} — {section}\n\n{body}" if CHUNK_HEADER else body
        meta = dict(metadata)
        meta.update({"title": title, "section": section, "chunk": len(chunks)})
        chunks.append(Chunk(text=text, source=source, metadata=meta))

    for section, section_text in _sections(text, title):
        blocks: list[str] = []
        for block in _blocks(section_text):
            blocks.extend(_split_oversized(block, CHUNK_SIZE))

        current: list[str] = []
        length = 0
        for block in blocks:
            add = len(block) + 2
            if current and length + add > CHUNK_SIZE:
                emit(current, section)
                # Перекриття: останні абзаци попереднього фрагмента, якщо
                # вони вкладаються в CHUNK_OVERLAP і не займають увесь фрагмент.
                carry: list[str] = []
                carried = 0
                for old in reversed(current):
                    if carried + len(old) > CHUNK_OVERLAP or len(carry) + 1 >= len(current):
                        break
                    carry.insert(0, old)
                    carried += len(old) + 2
                current, length = carry, sum(len(b) + 2 for b in carry)
            current.append(block)
            length += add
        if current:
            emit(current, section)
    return chunks


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    """Прочитати колекцію й повернути всі її фрагменти."""
    chunks: list[Chunk] = []
    for source, metadata, body in load_documents(docs_dir):
        chunks.extend(split(body, source, metadata))
    return chunks
