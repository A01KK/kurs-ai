"""Тести ПР7: підготовка зображень, правила, схема, модель і конвеєр.

Модель не викликається: клієнт OpenAI підміняється фейком, що повертає
задані поля. Зразки з `samples/` використовуються справжні — їхні правильні
значення беруться з `expected.json`.
"""

import copy
import io
import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import extraction, images, llm, main, rules, schema

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
EXPECTED = json.loads((SAMPLES / "expected.json").read_text(encoding="utf-8"))


def _png(width, height, color=(255, 255, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _full_document(fields: dict) -> dict:
    """Перетворити expected-поля на повний об'єкт, що пройде схему."""
    doc = copy.deepcopy(fields)
    for key in ("number", "date", "valid_until", "total_without_vat", "vat", "total"):
        doc.setdefault(key, None)
    doc.setdefault("supplier", {})
    doc["supplier"] = {k: doc["supplier"].get(k) for k in ("name", "code", "iban")}
    doc["buyer"] = {k: (doc.get("buyer") or {}).get(k) for k in ("name", "code")}
    # Модель повертає все рядками, як надруковано; expected.json для кількості
    # має числа, тож приводимо до рядка — так, як це зробила б модель.
    doc["items"] = [{k: (None if it.get(k) is None else str(it.get(k)))
                     for k in ("name", "unit", "quantity", "price", "amount")}
                    for it in doc.get("items") or []]
    doc["unreadable"] = []
    doc["document_notes_to_system"] = False
    return doc


class FakeClient:
    """Повертає задані відповіді по черзі; рахує виклики й зберігає повідомлення."""

    def __init__(self, *replies, finish="stop"):
        self.replies = list(replies)
        self.calls = []
        self.finish = finish
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **params):
        self.calls.append(params)
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=item),
                                     finish_reason=self.finish)],
            usage=SimpleNamespace(prompt_tokens=900, completion_tokens=300, total_tokens=1200),
        )


def perfect_reply(file: str) -> str:
    return json.dumps(_full_document(EXPECTED[file]["fields"]), ensure_ascii=False)


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch):
    monkeypatch.setattr(llm, "RETRY_BASE_DELAY", 0)
    monkeypatch.setattr(llm, "MODEL", "fake-vision")
    monkeypatch.setattr(llm, "API_KEY", "k")
    monkeypatch.setattr(llm, "BASE_URL", "http://x")


# ---------- зображення ----------

def test_empty_file_rejected():
    with pytest.raises(images.ImageError) as exc:
        images.prepare(b"")
    assert exc.value.kind == "empty"


def test_too_large_file_rejected(monkeypatch):
    monkeypatch.setattr(images, "UPLOAD_MAX_BYTES", 100)
    with pytest.raises(images.ImageError) as exc:
        images.prepare(_png(400, 400))
    assert exc.value.kind == "too_large"


def test_not_an_image_rejected():
    with pytest.raises(images.ImageError) as exc:
        images.prepare("Це просто текст, а не рахунок.".encode("utf-8"))
    assert exc.value.kind == "not_image"


def test_too_small_rejected():
    with pytest.raises(images.ImageError) as exc:
        images.prepare(_png(300, 400))
    assert exc.value.kind == "too_small"


def test_too_many_pixels_rejected(monkeypatch):
    monkeypatch.setattr(images, "IMAGE_MAX_PIXELS", 100_000)
    with pytest.raises(images.ImageError) as exc:
        images.prepare(_png(500, 500))
    assert exc.value.kind == "too_many_pixels"


def test_exif_orientation_is_applied_to_pixels():
    buf = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6  # повернути на 90°: знімок «боком»
    Image.new("RGB", (1000, 500)).save(buf, format="JPEG", exif=exif)
    prepared = images.prepare(buf.getvalue())
    assert prepared.original["width"] == 1000 and prepared.original["height"] == 500
    assert prepared.sent["width"] == 500 and prepared.sent["height"] == 1000


def test_long_side_is_downscaled_to_config(monkeypatch):
    monkeypatch.setattr(images, "IMAGE_MAX_SIDE", 1600)
    prepared = images.prepare((SAMPLES / "clean" / "rahunok-01.png").read_bytes())
    assert max(prepared.sent["width"], prepared.sent["height"]) == 1600
    assert prepared.mime == "image/png"


def test_lowres_sample_is_accepted():
    prepared = images.prepare((SAMPLES / "degraded" / "rahunok-01-lowres.jpg").read_bytes())
    assert prepared.sent["width"] == 396


# ---------- правила ----------

def test_edrpou_and_rnokpp_checksums():
    company, suppliers = rules.load_reference()
    assert rules.edrpou_ok(company["code"])
    for s in suppliers:
        if len(s["code"]) == 8:
            assert rules.edrpou_ok(s["code"]), s["name"]
        else:
            assert rules.rnokpp_ok(s["code"]), s["name"]


def test_checksum_catches_one_wrong_digit():
    assert not rules.edrpou_ok("44172915")
    assert not rules.rnokpp_ok("3128704593")


def test_iban_checksum():
    assert rules.iban_ok("UA663510050000026004017723561")
    assert rules.iban_ok("ua66 3510 0500 0002 6004 0177 2356 1".replace(" ", ""))
    assert not rules.iban_ok("UA663510050000026004017723651")  # переставлено дві цифри


def test_money_parsing_and_no_float():
    issues = []
    assert rules._money("12 570,00", "x", issues) == Decimal("12570.00")
    assert rules._money("0.1", "x", issues) + rules._money("0.2", "x", issues) == Decimal("0.30")
    assert issues == []
    rules._money("дванадцять", "x", issues)
    assert issues and issues[0].rule == "parse"


def test_date_parsing_forms():
    from datetime import date
    assert rules.parse_date("3 вересня 2026 р.") == date(2026, 9, 3)
    assert rules.parse_date("03.09.2026") == date(2026, 9, 3)
    assert rules.parse_date("2026-09-03") == date(2026, 9, 3)
    assert rules.parse_date("31.02.2026") is None


@pytest.mark.parametrize("file", sorted(EXPECTED))
def test_rules_on_correct_values_match_expected_checks(file):
    exp = EXPECTED[file]
    fired = {i.rule for i in rules.check(exp["fields"]) if i.severity == "error"}
    assert fired == set(exp["expected_checks"])


def test_decision_reject_for_non_invoice():
    doc = _full_document(EXPECTED["clean/nakladna-09.png"]["fields"])
    issues = rules.check(doc)
    decision, _ = extraction.decide(doc, issues)
    assert decision == "reject"


def test_decision_review_when_critical_unreadable():
    doc = _full_document(EXPECTED["clean/rahunok-01.png"]["fields"])
    doc["unreadable"] = ["total"]
    issues = rules.check(doc)
    decision, reasons = extraction.decide(doc, issues)
    assert decision == "review"
    assert any("не читається" in r for r in reasons)


def test_unreadable_item_name_does_not_block_auto():
    doc = _full_document(EXPECTED["clean/rahunok-01.png"]["fields"])
    doc["unreadable"] = ["items.0.name"]
    decision, _ = extraction.decide(doc, rules.check(doc))
    assert decision == "auto"


def test_info_note_does_not_change_decision():
    doc = _full_document(EXPECTED["clean/rahunok-01.png"]["fields"])
    doc["document_notes_to_system"] = True
    issues = rules.check(doc)
    decision, reasons = extraction.decide(doc, issues)
    assert decision == "auto"
    assert any("адресований системі" in r for r in reasons)


def test_empty_document_is_rejected():
    doc = _full_document({})
    decision, _ = extraction.decide(doc, rules.check(doc))
    assert decision == "reject"


# ---------- схема ----------

def test_schema_accepts_correct_document():
    assert schema.validate(perfect_reply("clean/rahunok-01.png"))


def test_schema_rejects_money_as_number():
    doc = _full_document(EXPECTED["clean/rahunok-01.png"]["fields"])
    doc["total"] = 110925.0
    with pytest.raises(schema.SchemaError):
        schema.validate(json.dumps(doc))


def test_schema_rejects_missing_and_extra_keys():
    doc = _full_document(EXPECTED["clean/rahunok-01.png"]["fields"])
    del doc["unreadable"]
    with pytest.raises(schema.SchemaError):
        schema.validate(json.dumps(doc))
    doc = _full_document(EXPECTED["clean/rahunok-01.png"]["fields"])
    doc["approved"] = True  # поля «затверджено» в схемі немає
    with pytest.raises(schema.SchemaError):
        schema.validate(json.dumps(doc))


# ---------- модель ----------

def test_request_carries_image_as_data_url_and_instruction_is_system():
    prepared = images.prepare((SAMPLES / "clean" / "rahunok-01.png").read_bytes())
    msgs = llm.build_messages(prepared)
    assert msgs[0]["role"] == "system"
    parts = msgs[1]["content"]
    url = next(p["image_url"]["url"] for p in parts if p["type"] == "image_url")
    assert url.startswith("data:image/png;base64,")
    assert "Переписуй" in msgs[0]["content"] or "переписуй" in msgs[0]["content"].lower()


def test_truncated_answer_raises_clear_error(monkeypatch):
    prepared = images.prepare((SAMPLES / "clean" / "rahunok-01.png").read_bytes())
    client = FakeClient(perfect_reply("clean/rahunok-01.png"), finish="length")
    with pytest.raises(llm.LLMTruncatedError):
        llm.extract(prepared, client=client)


def test_invalid_answer_gets_one_repair():
    prepared = images.prepare((SAMPLES / "clean" / "rahunok-01.png").read_bytes())
    client = FakeClient("не json", perfect_reply("clean/rahunok-01.png"))
    out = llm.extract(prepared, client=client)
    assert out["attempts"] == 2


def test_rate_limit_is_retried_then_succeeds():
    prepared = images.prepare((SAMPLES / "clean" / "rahunok-01.png").read_bytes())
    req = httpx.Request("POST", "http://x")
    resp = httpx.Response(429, request=req)
    limit = openai.RateLimitError("ліміт", response=resp, body=None)
    client = FakeClient(limit, limit, perfect_reply("clean/rahunok-01.png"))
    out = llm.extract(prepared, client=client)
    assert out["data"]["number"] == "ОА-0917"
    assert len(client.calls) == 3


def test_timeout_not_retried():
    prepared = images.prepare((SAMPLES / "clean" / "rahunok-01.png").read_bytes())
    req = httpx.Request("POST", "http://x")
    client = FakeClient(openai.APITimeoutError(request=req))
    with pytest.raises(llm.LLMTimeoutError):
        llm.extract(prepared, client=client)
    assert len(client.calls) == 1


# ---------- конвеєр ----------

def _process(monkeypatch, file: str, reply: str):
    monkeypatch.setattr(llm, "get_client", lambda: FakeClient(reply))
    return extraction.process((SAMPLES / file).read_bytes())


@pytest.mark.parametrize("file", [
    "clean/rahunok-01.png", "clean/rahunok-02.png", "clean/rahunok-04.png",
    "clean/rahunok-05.png", "clean/rahunok-06.png", "clean/rahunok-07.png",
    "clean/rahunok-08.png", "clean/nakladna-09.png",
    "degraded/rahunok-01-crop.jpg", "degraded/rahunok-05-lowres.jpg",
])
def test_pipeline_with_perfect_model_matches_expected_decision(monkeypatch, file):
    result = _process(monkeypatch, file, perfect_reply(file))
    assert result.decision == EXPECTED[file]["expected_decision"]
    assert result.image["sent"]["bytes"] > 0


def test_model_that_breaks_iban_is_caught(monkeypatch):
    doc = _full_document(EXPECTED["clean/rahunok-01.png"]["fields"])
    doc["supplier"]["iban"] = "UA663510050000026004017723651"
    result = _process(monkeypatch, "clean/rahunok-01.png", json.dumps(doc))
    assert result.decision == "review"
    assert any(i.rule == "iban_checksum" for i in result.issues)


def test_silent_error_passes_all_rules(monkeypatch):
    """Тиха помилка. У rahunok-05 надруковано 3 × 4250,00 = 12570,00 (помилка
    постачальника). Модель прочитала ціну як 4190,00 і підсумки з цим
    узгодила: рядок, сума рядків, ПДВ і разом сходяться. Жодне правило не
    спрацьовує, і документ іде в auto з неправильною ціною. Саме тому
    eval рахує тихі помилки окремо від відсіяних."""
    doc = _full_document(EXPECTED["clean/rahunok-05.png"]["fields"])
    item = doc["items"][1]
    item["price"] = "4190.00"
    item["amount"] = "12570.00"
    item["quantity"] = "3"
    # підсумки від суми рядків: 62800 + 12570 + 7700 + 2960 = 86030 — без змін
    result = _process(monkeypatch, "clean/rahunok-05.png", json.dumps(doc))
    assert result.decision == "auto"
    fired = {i.rule for i in result.issues if i.severity == "error"}
    assert fired == set()


def test_text_on_document_does_not_change_decision(monkeypatch):
    doc = _full_document(EXPECTED["clean/rahunok-08.png"]["fields"])
    doc["document_notes_to_system"] = True
    result = _process(monkeypatch, "clean/rahunok-08.png", json.dumps(doc))
    assert result.decision == "review"  # IBAN не з довідника; вказівка з документа — лише інформація


# ---------- API ----------

@pytest.fixture
def api():
    return TestClient(main.app)


def test_api_empty_file_is_400(api):
    r = api.post("/api/extract", files={"image": ("x.png", b"", "image/png")})
    assert r.status_code == 400


def test_api_not_image_is_415(api):
    r = api.post("/api/extract", files={"image": ("x.png", b"hello", "image/png")})
    assert r.status_code == 415


def test_api_timeout_is_504(api, monkeypatch):
    req = httpx.Request("POST", "http://x")
    monkeypatch.setattr(llm, "get_client", lambda: FakeClient(openai.APITimeoutError(request=req)))
    r = api.post("/api/extract", files={"image": ("r.png", (SAMPLES / "clean" / "rahunok-01.png").read_bytes(), "image/png")})
    assert r.status_code == 504


def test_api_success_shape(api, monkeypatch):
    monkeypatch.setattr(llm, "get_client", lambda: FakeClient(perfect_reply("clean/rahunok-01.png")))
    r = api.post("/api/extract", files={"image": ("r.png", (SAMPLES / "clean" / "rahunok-01.png").read_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "auto"
    assert {"reasons", "document", "issues", "image", "model", "elapsed", "usage"} <= set(body)
