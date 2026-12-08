"""Модуль inference: єдине місце застосунку, яке знає про модель.

Тут живуть ваги, поріг упевненості й формат «сирого» результату моделі.
Веб-рівень (`app/main.py`) отримує звідси готовий структурований список
знайдених обʼєктів і нічого не знає ані про `ultralytics`, ані про те,
у якому вигляді модель віддає рамки.

Рішення, ухвалені тут:

* Модель завантажується один раз, ліниво або при старті застосунку (див.
  `load_model`), і далі перевикористовується. Ваги — кілька мегабайтів, але
  їх розбір і ініціалізація займають секунди; повторювати це на кожен запит
  було б марно.
* Поріг упевненості має типове значення 0.25, але передається параметром.
  Веб-рівень дає користувачеві його змінювати; межі 0..1 перевіряються тут.
* Координати рамок віддаються в пікселях вихідного зображення у форматі
  `x1, y1, x2, y2` (лівий верхній і правий нижній кути). Це однозначно і не
  залежить від того, як модель масштабувала картинку всередині.
* Час inference міряємо навколо самого виклику моделі (`perf_counter`).
  Декодування файлу сюди не входить — це окрема, дешева частина.
* Помилки розділені: некоректний файл — проблема запиту (400); модель не
  завантажилася — проблема сервера (503); збій під час передбачення — (500).
* Модель не є потокобезпечною для одночасних викликів, тому передбачення
  йде під блокуванням. FastAPI виконує синхронні ендпоінти в пулі потоків,
  і без блокування два запити могли б зіпсувати один одного.
"""

import logging
import threading
import time

import cv2
import numpy as np

WEIGHTS = "yolov8n.pt"
DEFAULT_CONFIDENCE = 0.25

logger = logging.getLogger(__name__)

_model = None
_model_lock = threading.Lock()
_predict_lock = threading.Lock()


class DetectionError(Exception):
    """Базова помилка детекції.

    `status_code` — HTTP-статус, який отримає клієнт веб-застосунку.
    Текст (`str(exc)`) — повідомлення, придатне для користувача.
    """

    status_code = 500


class EmptyImageError(DetectionError):
    """Надіслано порожній файл."""

    status_code = 400


class InvalidImageError(DetectionError):
    """Файл не є зображенням, його не вдалося прочитати або він надто великий."""

    status_code = 400


class InvalidParameterError(DetectionError):
    """Параметр поза допустимими межами, наприклад поріг поза 0..1."""

    status_code = 400


class ModelUnavailableError(DetectionError):
    """Ваги моделі не завантажилися — застосунок не може працювати."""

    status_code = 503


def load_model():
    """Повернути готову до роботи модель, завантаживши її лише один раз.

    Подвійна перевірка під блокуванням гарантує, що паралельні запити на
    старті не запустять завантаження вагів удруге. Якщо завантаження не
    вдалося, `_model` лишається порожнім, і наступний виклик спробує знову.
    """
    global _model
    if _model is not None:
        return _model

    with _model_lock:
        if _model is None:
            try:
                from ultralytics import YOLO

                _model = YOLO(WEIGHTS)
            except Exception as exc:
                logger.exception("Не вдалося завантажити ваги %s", WEIGHTS)
                raise ModelUnavailableError("Модель детекції недоступна. Спробуйте пізніше.") from exc
    return _model


def _decode_image(image_bytes: bytes) -> np.ndarray:
    """Декодувати байти у масив пікселів (BGR, як у OpenCV) або впасти з помилкою.

    Навмисно не використовуємо PIL: ultralytics підміняє `PIL.Image.open` так,
    що на невалідному файлі він намагається встановити `pi-heif` через pip
    прямо під час запиту. `cv2.imdecode` на сміття просто повертає None.
    """
    if not image_bytes:
        raise EmptyImageError("Файл порожній. Оберіть зображення.")
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise InvalidImageError("Файл не є зображенням або пошкоджений.")
    return image


def detect(image_bytes: bytes, confidence: float = DEFAULT_CONFIDENCE) -> dict:
    """Знайти обʼєкти на зображенні.

    Повертає словник:
        count         — кількість знайдених обʼєктів
        threshold     — поріг, із яким виконано фільтрацію
        inference_ms  — час виконання моделі в мілісекундах
        image         — розміри вхідного зображення (width, height)
        detections    — список {class, class_id, confidence, box}
    """
    if not isinstance(confidence, (int, float)) or not 0.0 <= confidence <= 1.0:
        raise InvalidParameterError("Поріг упевненості має бути числом від 0 до 1.")

    image = _decode_image(image_bytes)
    model = load_model()

    try:
        with _predict_lock:
            started = time.perf_counter()
            # Ultralytics сам відсікає передбачення нижче `conf`; додатковий
            # фільтр нижче робить правило явним і читабельним.
            results = model.predict(image, conf=confidence, verbose=False)
            inference_ms = (time.perf_counter() - started) * 1000
    except Exception as exc:
        logger.exception("Збій під час передбачення")
        raise DetectionError("Не вдалося розпізнати зображення.") from exc

    result = results[0]
    names = result.names
    detections = []
    for box, score, cls in zip(
        result.boxes.xyxy.tolist(),
        result.boxes.conf.tolist(),
        result.boxes.cls.tolist(),
    ):
        if score < confidence:
            continue
        class_id = int(cls)
        x1, y1, x2, y2 = box
        detections.append({
            "class": names[class_id],
            "class_id": class_id,
            "confidence": round(score, 4),
            "box": {
                "x1": round(x1, 1),
                "y1": round(y1, 1),
                "x2": round(x2, 1),
                "y2": round(y2, 1),
            },
        })

    detections.sort(key=lambda d: d["confidence"], reverse=True)

    return {
        "count": len(detections),
        "threshold": confidence,
        "inference_ms": round(inference_ms, 1),
        "image": {"width": int(image.shape[1]), "height": int(image.shape[0])},
        "detections": detections,
    }
