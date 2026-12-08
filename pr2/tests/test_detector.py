"""Тести ПР2: модуль inference і веб-рівень.

Запуск із папки pr2 (ваги yolov8n.pt завантажаться автоматично при першому
запуску, якщо їх немає поруч):

    python -m unittest discover -s tests -v

Тести на справжній моделі беруть тестові зображення з пакета ultralytics,
тож не потребують ваших фотографій. Тести HTTP-рівня пропускаються, якщо не
встановлено httpx (його немає в requirements.txt, бо застосунку він не потрібен).
"""

import io
import sys
import unittest
from pathlib import Path

PR2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PR2))

from PIL import Image  # noqa: E402

from app import detector  # noqa: E402


def sample_image_bytes(name: str = "bus.jpg") -> bytes:
    import ultralytics

    path = Path(ultralytics.__file__).parent / "assets" / name
    return path.read_bytes()


def png_bytes(color=(200, 30, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), color).save(buf, format="PNG")
    return buf.getvalue()


class ErrorHandlingTests(unittest.TestCase):
    """Некоректний ввід має давати зрозумілу помилку, а не падіння моделі."""

    def test_empty_file_is_400(self):
        with self.assertRaises(detector.EmptyImageError) as ctx:
            detector.detect(b"")
        self.assertEqual(ctx.exception.status_code, 400)

    def test_not_an_image_is_400(self):
        with self.assertRaises(detector.InvalidImageError) as ctx:
            detector.detect(b"this is plain text, not a picture")
        self.assertEqual(ctx.exception.status_code, 400)

    def test_truncated_image_is_400(self):
        truncated = sample_image_bytes()[:500]
        with self.assertRaises(detector.InvalidImageError):
            detector.detect(truncated)

    def test_threshold_out_of_range_is_400(self):
        for bad in (-0.1, 1.5, float("nan")):
            with self.subTest(threshold=bad):
                with self.assertRaises(detector.InvalidParameterError) as ctx:
                    detector.detect(png_bytes(), confidence=bad)
                self.assertEqual(ctx.exception.status_code, 400)


class ModelTests(unittest.TestCase):
    def test_model_is_loaded_once(self):
        first = detector.load_model()
        second = detector.load_model()
        self.assertIs(first, second)

    def test_blank_image_has_no_detections(self):
        result = detector.detect(png_bytes(), confidence=0.25)
        self.assertEqual(result["count"], 0)
        self.assertEqual(result["detections"], [])
        self.assertEqual(result["image"], {"width": 320, "height": 240})

    def test_bus_image_structure_and_threshold(self):
        result = detector.detect(sample_image_bytes("bus.jpg"), confidence=0.25)

        self.assertEqual(result["count"], len(result["detections"]))
        self.assertGreater(result["inference_ms"], 0)
        self.assertEqual(result["threshold"], 0.25)

        width, height = result["image"]["width"], result["image"]["height"]
        for d in result["detections"]:
            self.assertIsInstance(d["class"], str)
            self.assertGreaterEqual(d["confidence"], 0.25)
            self.assertLessEqual(d["confidence"], 1.0)
            box = d["box"]
            self.assertLess(box["x1"], box["x2"])
            self.assertLess(box["y1"], box["y2"])
            self.assertTrue(0 <= box["x1"] and box["x2"] <= width)
            self.assertTrue(0 <= box["y1"] and box["y2"] <= height)

    def test_higher_threshold_never_adds_detections(self):
        data = sample_image_bytes("bus.jpg")
        low = detector.detect(data, confidence=0.1)
        high = detector.detect(data, confidence=0.7)
        self.assertGreaterEqual(low["count"], high["count"])
        for d in high["detections"]:
            self.assertGreaterEqual(d["confidence"], 0.7)

    def test_detections_are_sorted_by_confidence(self):
        result = detector.detect(sample_image_bytes("zidane.jpg"), confidence=0.1)
        scores = [d["confidence"] for d in result["detections"]]
        self.assertEqual(scores, sorted(scores, reverse=True))


try:
    from fastapi.testclient import TestClient
    from app.main import app

    HTTP_AVAILABLE = True
except Exception:  # httpx або fastapi недоступні
    HTTP_AVAILABLE = False


@unittest.skipUnless(HTTP_AVAILABLE, "потрібні fastapi і httpx для TestClient")
class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_index_page(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)

    def test_detect_success(self):
        files = {"image": ("bus.jpg", sample_image_bytes("bus.jpg"), "image/jpeg")}
        response = self.client.post("/api/detect", files=files, params={"confidence": 0.25})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIn("inference_ms", body)
        self.assertEqual(body["threshold"], 0.25)

    def test_empty_upload_is_400(self):
        files = {"image": ("empty.jpg", b"", "image/jpeg")}
        response = self.client.post("/api/detect", files=files)
        self.assertEqual(response.status_code, 400)
        self.assertIn("detail", response.json())

    def test_not_an_image_is_400(self):
        files = {"image": ("note.txt", b"hello", "text/plain")}
        response = self.client.post("/api/detect", files=files)
        self.assertEqual(response.status_code, 400)

    def test_threshold_out_of_range_is_422(self):
        files = {"image": ("bus.jpg", png_bytes(), "image/png")}
        response = self.client.post("/api/detect", files=files, params={"confidence": 2})
        self.assertEqual(response.status_code, 422)

    def test_oversized_upload_is_413(self):
        from app.main import MAX_UPLOAD_BYTES

        big = b"\0" * (MAX_UPLOAD_BYTES + 1)
        files = {"image": ("big.jpg", big, "image/jpeg")}
        response = self.client.post("/api/detect", files=files)
        self.assertEqual(response.status_code, 413)


if __name__ == "__main__":
    unittest.main()
