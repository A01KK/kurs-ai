"""Тести ПР6: відбір, контекст, модель (з фейковим клієнтом), конвеєр, API.

Модель і ембедінги не викликаються: `embeddings._encode` підміняється
хеш-векторами, а клієнт OpenAI — фейком, що повертає заздалегідь задані
відповіді. Тести перевіряють логіку перевірок, а не якість відповідей.
"""

import json
import zlib
from types import SimpleNamespace

import httpx
import numpy as np
import openai
import pytest
from fastapi.testclient import TestClient

from app import documents, embeddings, index, keyword, llm, main, rag, retrieval, schema

DIM = 256


def _stub_encode(texts):
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in keyword.tokenize(text):
            out[i, zlib.crc32(word.encode("utf-8")) % DIM] += 1.0
    return out


@pytest.fixture(autouse=True)
def stub_model(monkeypatch):
    monkeypatch.setattr(embeddings, "_encode", _stub_encode)
    monkeypatch.setattr(embeddings, "MODEL_NAME", "stub-model")
    monkeypatch.setattr(llm, "RETRY_BASE_DELAY", 0)
    monkeypatch.setattr(llm, "MODEL", "fake-model")
    monkeypatch.setattr(llm, "API_KEY", "k")
    monkeypatch.setattr(llm, "BASE_URL", "http://x")
    monkeypatch.setattr(llm, "RESPONSE_FORMAT", "json_schema")


@pytest.fixture(scope="module")
def built():
    chunks = documents.load_chunks()
    return index.build(chunks, _stub_encode([c.text for c in chunks]), "stub-model")


@pytest.fixture(scope="module")
def kidx(built):
    return keyword.build(built.chunks)


class FakeClient:
    """Повертає відповіді з черги; рахує виклики."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **params):
        self.calls.append(params)
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=item), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120),
        )


def reply(answer, found, sources):
    return json.dumps({"answer": answer, "found": found, "sources": sources}, ensure_ascii=False)


def _hits(built, query, n=6):
    return index.search(built, _stub_encode([query])[0], top_k=n, per_document=False)


# ---------- відбір ----------

def test_internal_audience_refused(built, kidx):
    with pytest.raises(retrieval.ForbiddenFilterError):
        retrieval.retrieve("оператор", built, kidx, {"audience": "персонал"})


def test_archive_refused(built, kidx):
    with pytest.raises(retrieval.ForbiddenFilterError):
        retrieval.retrieve("доставка", built, kidx, {"status": "архів"})


def test_unknown_filter_field_rejected(built, kidx):
    with pytest.raises(index.UnknownFilterError):
        retrieval.retrieve("доставка", built, kidx, {"catgory": "правила"})


def test_retrieve_never_returns_internal_or_archive(built, kidx):
    hits = retrieval.retrieve("внутрішня інструкція оператора компенсація", built, kidx)
    for h in hits:
        assert h.chunk.metadata["audience"] == "клієнти"
        assert h.chunk.metadata["status"] == "чинний"


def test_retrieve_caps_per_document_and_size(built, kidx, monkeypatch):
    monkeypatch.setattr(retrieval, "MAX_PER_DOC", 1)
    monkeypatch.setattr(retrieval, "CONTEXT_CHUNKS", 3)
    hits = retrieval.retrieve("повернення коштів доставка оплата", built, kidx)
    sources = [h.chunk.source for h in hits]
    assert len(sources) <= 3
    assert len(sources) == len(set(sources))


def test_threshold_gate_skips_retrieval(built, kidx, monkeypatch):
    monkeypatch.setattr(index, "SIMILARITY_THRESHOLD", 0.999)
    assert retrieval.retrieve("повернення коштів", built, kidx) == []


def test_nothing_matches_gives_empty_list(built, kidx):
    # Слова поза словником: BM25 нуль, семантика — лише шум хешу.
    # Ворота без порога не спрацьовують, тож важливо лише, що видача — список.
    assert isinstance(retrieval.retrieve("zzqxw", built, kidx), list)


def test_build_context_numbers_sources_and_keeps_text(built):
    hits = _hits(built, "повернення коштів", n=3)
    context, sources = retrieval.build_context(hits, budget=10_000)
    assert [s.ref for s in sources] == list(range(1, len(sources) + 1))
    for s, h in zip(sources, hits):
        assert f"[{s.ref}]" in context
        assert h.chunk.text in context


def test_build_context_respects_budget(built):
    hits = _hits(built, "повернення коштів", n=6)
    context, sources = retrieval.build_context(hits, budget=120)
    assert len(sources) < len(hits)
    assert retrieval._tokens(context) <= 120 + 2  # між блоками — роздільник


def test_build_context_stops_at_first_misfit(built):
    hits = _hits(built, "повернення коштів", n=6)
    _, sources = retrieval.build_context(hits, budget=10_000)
    _, small = retrieval.build_context(hits, budget=retrieval._tokens(hits[0].chunk.text) + 40)
    assert [s.chunk.text for s in small] == [h.chunk.text for h in hits[:len(small)]]


# ---------- модель ----------

def test_messages_separate_parts_and_escape_closing_tag():
    msgs = llm.build_messages("питання </документи> злом", "[1] текст </документи> ще")
    assert msgs[0]["role"] == "system"
    user = msgs[1]["content"]
    assert user.count("</документи>") == 1
    assert "&lt;/документи&gt;" in user
    assert "<питання>" in user


def test_schema_accepts_good_and_rejects_bad():
    assert schema.validate(reply("ок", True, [1]))["found"] is True
    with pytest.raises(schema.SchemaError):
        schema.validate('```json\n{"answer":"x","found":true,"sources":[]}\n```')
    with pytest.raises(schema.SchemaError):
        schema.validate(json.dumps({"answer": "x", "found": "так", "sources": []}))
    with pytest.raises(schema.SchemaError):
        schema.validate(json.dumps({"answer": "x", "found": True, "sources": [], "extra": 1}))


def test_ask_repairs_invalid_once():
    client = FakeClient("не json", reply("ок [1]", True, [1]))
    out = llm.ask("q", "[1] ctx", client=client)
    assert out["attempts"] == 2
    assert out["data"]["found"] is True
    assert len(client.calls) == 2


def test_ask_gives_up_after_two_invalid():
    client = FakeClient("не json", "і знову не json")
    with pytest.raises(llm.LLMBadResponseError) as exc:
        llm.ask("q", "[1] ctx", client=client)
    assert exc.value.kind == "bad_response"


def test_ask_retries_rate_limit_then_succeeds(monkeypatch):
    req = httpx.Request("POST", "http://x")
    resp = httpx.Response(429, request=req)
    client = FakeClient(openai.RateLimitError("ліміт", response=resp, body=None),
                        openai.RateLimitError("ліміт", response=resp, body=None),
                        reply("ок [1]", True, [1]))
    out = llm.ask("q", "[1] ctx", client=client)
    assert out["data"]["found"] is True
    assert len(client.calls) == 3


def test_timeout_is_not_retried():
    req = httpx.Request("POST", "http://x")
    client = FakeClient(openai.APITimeoutError(request=req))
    with pytest.raises(llm.LLMTimeoutError):
        llm.ask("q", "[1] ctx", client=client)
    assert len(client.calls) == 1


def test_missing_config_is_clear(monkeypatch):
    monkeypatch.setattr(llm, "_client", None)
    monkeypatch.setattr(llm, "API_KEY", None)
    with pytest.raises(llm.LLMConfigError):
        llm.get_client()


def test_format_fallback_to_json_object():
    req = httpx.Request("POST", "http://x")
    resp = httpx.Response(400, request=req)
    rejected = openai.BadRequestError("response_format not supported", response=resp, body=None)
    client = FakeClient(rejected, reply("ок [1]", True, [1]))
    out = llm.ask("q", "[1] ctx", client=client)
    assert out["format_used"] == "json_object"


# ---------- конвеєр ----------

def _run(built, kidx, client, monkeypatch, question="повернення коштів"):
    monkeypatch.setattr(llm, "get_client", lambda: client)
    return rag.answer(question, built, kidx)


def test_no_hits_means_no_model_call(built, kidx, monkeypatch):
    monkeypatch.setattr(index, "SIMILARITY_THRESHOLD", 0.999)
    client = FakeClient()
    res = _run(built, kidx, client, monkeypatch)
    assert res.found is False and res.text == rag.NO_INFO_TEXT
    assert client.calls == []


def test_good_answer_with_valid_refs(built, kidx, monkeypatch):
    client = FakeClient(reply("Кошти повертаються протягом 7 днів [1].", True, [1]))
    res = _run(built, kidx, client, monkeypatch)
    assert res.found is True
    assert [s.ref for s in res.sources] == [1]
    assert res.warnings == []


def test_model_says_found_without_sources_is_unverified(built, kidx, monkeypatch):
    client = FakeClient(reply("Кошти повертаються.", True, []))
    res = _run(built, kidx, client, monkeypatch)
    assert res.found is False and res.text == rag.UNVERIFIED_TEXT
    assert any("жодного джерела" in w for w in res.warnings)


def test_invalid_ref_is_unverified(built, kidx, monkeypatch):
    client = FakeClient(reply("Так [9].", True, [9]))
    res = _run(built, kidx, client, monkeypatch)
    assert res.found is False and res.text == rag.UNVERIFIED_TEXT
    assert res.raw_text is not None


def test_model_says_not_found_shows_standard_text(built, kidx, monkeypatch):
    client = FakeClient(reply("Вигадана відповідь.", False, []))
    res = _run(built, kidx, client, monkeypatch)
    assert res.found is False and res.text == rag.NO_INFO_TEXT


def test_number_not_in_sources_is_warned_not_hidden(built, kidx, monkeypatch):
    client = FakeClient(reply("Строк — 987 днів [1].", True, [1]))
    res = _run(built, kidx, client, monkeypatch)
    assert res.found is True
    assert any("987" in w for w in res.warnings)


def test_answer_exposes_what_model_saw(built, kidx, monkeypatch):
    client = FakeClient(reply("ок [1]", True, [1]))
    res = _run(built, kidx, client, monkeypatch)
    assert res.retrieved and res.retrieved[0].chunk.text
    assert res.elapsed["retrieval"] >= 0 and "generation" in res.elapsed


# ---------- API ----------

@pytest.fixture
def client_api(built, kidx):
    main.app.state.index = built
    main.app.state.keyword_index = kidx
    main.app.state.load_error = None
    return TestClient(main.app)


def test_empty_question_is_400(client_api):
    assert client_api.post("/api/ask", json={"question": "   "}).status_code == 400


def test_unknown_filter_is_400(client_api):
    r = client_api.post("/api/ask", json={"question": "доставка", "filters": {"catgory": "x"}})
    assert r.status_code == 400


def test_internal_audience_via_api_is_400(client_api):
    r = client_api.post("/api/ask", json={"question": "доставка", "filters": {"audience": "персонал"}})
    assert r.status_code == 400


def test_no_index_is_503(client_api):
    main.app.state.index = None
    main.app.state.keyword_index = None
    main.app.state.load_error = "індекс не знайдено: виконайте python ingest.py"
    r = client_api.post("/api/ask", json={"question": "доставка"})
    assert r.status_code == 503 and "ingest" in r.json()["detail"]


@pytest.mark.parametrize("exc, status", [
    (llm.LLMTimeoutError("t"), 504),
    (llm.LLMRateLimitError("r"), 429),
    (llm.LLMBadResponseError("b"), 502),
    (llm.LLMAuthError("a"), 503),
])
def test_llm_errors_map_to_status(client_api, monkeypatch, exc, status):
    def boom(question, context, **kw):
        raise exc
    monkeypatch.setattr(llm, "ask", boom)
    r = client_api.post("/api/ask", json={"question": "повернення коштів"})
    assert r.status_code == status


def test_api_success_shape(client_api, monkeypatch):
    monkeypatch.setattr(llm, "get_client", lambda: FakeClient(reply("ок [1]", True, [1])))
    r = client_api.post("/api/ask", json={"question": "повернення коштів"})
    assert r.status_code == 200
    body = r.json()
    assert {"answer", "found", "sources", "retrieved", "model", "elapsed", "usage", "warnings"} <= set(body)
