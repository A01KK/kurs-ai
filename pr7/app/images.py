"""Підготовка зображення до надсилання моделі.

Файл від користувача — недовірені байти. Цей модуль відкриває їх, перевіряє
і вирішує, що з них піде моделі. Про модель він не знає: повертає
підготовлені байти й відомості про них; вкласти їх у запит — справа
`app/llm.py`.

Рішення, ухвалені тут:

* відкидаємо з поясненням: порожній файл, завеликий файл (за байтами),
  завелика роздільність (за пікселями — від «бомби» на 40 мегапікселів),
  не зображення або формат поза PNG/JPEG/WebP, замалий знімок (менше
  `IMAGE_MIN_SIDE` за коротшою стороною — цифр уже не розібрати);
* орієнтація з EXIF застосовується до пікселів (`exif_transpose`), бо
  переглядач показує знімок рівно, а модель бачить пікселі як є;
* зменшуємо, якщо довша сторона більша за `IMAGE_MAX_SIDE`: ціна в токенах
  росте з роздільністю, а 1600 px за довшою стороною тримає дрібний шрифт
  рахунку читабельним;
* формат надсилання — PNG за замовчуванням: текст без втрат. JPEG
  (`IMAGE_FORMAT=jpeg`) менший, але артефакти якраз біля цифр;
* різкість оцінюємо (дисперсія країв) і повертаємо в `notes`, але
  відсіюємо лише якщо `BLUR_MIN > 0`. Поріг мав би вийти з перевірки на
  зразках, а не з голови; за замовчуванням він вимкнений.
"""

import io
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv
from PIL import Image, ImageFilter, ImageOps, ImageStat

load_dotenv()

UPLOAD_MAX_MB = float(os.getenv("UPLOAD_MAX_MB", "10"))
UPLOAD_MAX_BYTES = int(UPLOAD_MAX_MB * 1024 * 1024)
IMAGE_MAX_SIDE = int(os.getenv("IMAGE_MAX_SIDE", "1600"))
IMAGE_MIN_SIDE = int(os.getenv("IMAGE_MIN_SIDE", "350"))
IMAGE_MAX_PIXELS = int(os.getenv("IMAGE_MAX_PIXELS", "40000000"))
IMAGE_FORMAT = os.getenv("IMAGE_FORMAT", "png").strip().lower()
JPEG_QUALITY = int(os.getenv("IMAGE_JPEG_QUALITY", "92"))
BLUR_MIN = float(os.getenv("BLUR_MIN", "0"))

ACCEPTED_FORMATS = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}

# Pillow сам перестраховується від «бомб»; наш поріг — явний і з конфігурації.
Image.MAX_IMAGE_PIXELS = IMAGE_MAX_PIXELS


class ImageError(Exception):
    """Файл не можна віддати моделі. `kind` — для вибору HTTP-статусу,
    повідомлення — для користувача."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


@dataclass
class PreparedImage:
    """Зображення, готове до надсилання.

    `data` і `mime` — те, що піде моделі. `original` і `sent` — розміри й
    байти до та після підготовки. `notes` — зауваження, наприклад
    оцінка різкості; сторінка їх показує, рішення вони не змінюють.
    """

    data: bytes
    mime: str
    original: dict
    sent: dict
    notes: list[str] = field(default_factory=list)


def _sharpness(img: Image.Image) -> float:
    """Дисперсія відгуку на краї в сірому: у різкого знімка велика, у
    розмитого — мала. Лише орієнтир, не вердикт."""
    edges = img.convert("L").filter(ImageFilter.FIND_EDGES)
    return round(ImageStat.Stat(edges).var[0], 1)


def prepare(content: bytes) -> PreparedImage:
    """Перевірити байти, що надійшли, і підготувати зображення для моделі.

    Непридатний файл — `ImageError` з `kind` і поясненням.
    """
    if not content:
        raise ImageError("empty", "Файл порожній. Оберіть зображення рахунку.")
    if len(content) > UPLOAD_MAX_BYTES:
        raise ImageError("too_large", f"Файл завеликий: максимум {UPLOAD_MAX_MB:g} МБ.")

    try:
        raw = Image.open(io.BytesIO(content))
        fmt = raw.format
        width, height = raw.size
    except Image.DecompressionBombError as exc:
        raise ImageError("too_many_pixels", "Зображення завелике за роздільністю.") from exc
    except Exception as exc:  # noqa: BLE001 — будь-що нечитабельне — не зображення
        raise ImageError("not_image", "Файл не є зображенням PNG, JPEG або WebP.") from exc

    if fmt not in ACCEPTED_FORMATS:
        raise ImageError("not_image", f"Формат {fmt or 'невідомий'} не підтримується: "
                                      "надішліть PNG, JPEG або WebP.")
    if width * height > IMAGE_MAX_PIXELS:
        raise ImageError("too_many_pixels",
                         f"Зображення {width}×{height} завелике: максимум {IMAGE_MAX_PIXELS:,} пікселів.")

    try:
        raw.load()
        img = ImageOps.exif_transpose(raw)  # орієнтація з EXIF — у пікселі
    except Exception as exc:  # noqa: BLE001 — обрізаний або зіпсутий файл
        raise ImageError("not_image", "Зображення пошкоджене або обрізане.") from exc

    if min(img.size) < IMAGE_MIN_SIDE:
        raise ImageError("too_small",
                         f"Знімок {img.size[0]}×{img.size[1]} замалий, щоб розібрати цифри. "
                         "Перезніміть документ ближче або в вищій роздільності.")

    notes: list[str] = []
    sharpness = _sharpness(img)
    notes.append(f"різкість: {sharpness}")
    if BLUR_MIN > 0 and sharpness < BLUR_MIN:
        raise ImageError("too_blurred", "Знімок розмитий. Перезніміть документ нерухомо.")

    original = {"width": width, "height": height, "bytes": len(content)}
    if max(img.size) > IMAGE_MAX_SIDE:
        scale = IMAGE_MAX_SIDE / max(img.size)
        img = img.resize((round(img.size[0] * scale), round(img.size[1] * scale)), Image.LANCZOS)

    buffer = io.BytesIO()
    if IMAGE_FORMAT == "jpeg":
        img.convert("RGB").save(buffer, format="JPEG", quality=JPEG_QUALITY)
        mime = "image/jpeg"
    else:
        img.save(buffer, format="PNG", optimize=True)
        mime = "image/png"
    data = buffer.getvalue()
    sent = {"width": img.size[0], "height": img.size[1], "bytes": len(data)}
    return PreparedImage(data=data, mime=mime, original=original, sent=sent, notes=notes)
