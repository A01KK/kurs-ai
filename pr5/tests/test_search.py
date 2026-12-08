"""Тести ПР5 з детермінованим стабом ембедінгів.

Справжня модель не потрібна: `embeddings._encode` підміняється хеш-
векторами за словами. Це перевіряє механіку (поділ, індекс, фільтри,
поріг, статуси API), а не якість семантики — її вимірює compare/.
"""

import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import documents, embeddings, index, keyword
from app.main import app

DIM = 256


def _stub_encode(texts: list[str]) -> np.ndarray:
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in keyword.tokenize(text):
            out[i, zlib.crc32(word.encode("utf-8")) % DIM] += 1.0
    return out


@pytest.fixture(autouse=True)
def stub_model(monkeypatch):
    monkeypatch.setattr(embeddings, "_encode", _stub_encode)
    monkeypatch.setattr(embeddings, "MODEL_NAME", "stub-model")


@pytest.fixture(scope="module")
def chunks():
    return documents.load_chunks()


@pytest.fixture(scope="module")
def built(chunks):
    vectors = _stub_encode([c.text for c in chunks])
    return index.build(chunks, vectors, "stub-model")


@pytest.fixture
def client(built, monkeypatch):
    """Клієнт без старту застосунку: стан підставляємо вручну."""
    app.state.index = built
    app.state.keyword_index = keyword.build(built.chunks)
    app.state.load_error = None
    return TestClient(app)


# ---------- поділ на фрагменти ----------

def test_collection_loads(chunks):
    assert len(chunks) > 50
    assert all(c.text.strip() for c in chunks)


def test_every_chunk_carries_title_and_section(chunks):
    for c in chunks:
        assert c.metadata["title"]
        assert c.metadata["section"] is not None
        assert c.text.startswith(c.metadata["title"])


def test_service_center_table_stays_whole(chunks):
    """Рядки таблиці сервісних центрів не мають розлітатися по фрагментах."""
    table = [c for c in chunks if c.source == "сервісні-центри.md" and "|" in c.text]
    assert table, "таблиці сервісних центрів немає у фрагментах"
    for c in table:
        rows = [line for line in c.text.splitlines() if line.startswith("|")]
        assert rows[0].count("|") == rows[-1].count("|")


def test_fragments_are_not_absurdly_long(chunks):
    assert max(len(c.text) for c in chunks) < 1500


# ---------- токенізація і BM25 ----------

def test_tokenize_keeps_negation():
    assert "не" in keyword.tokenize("не тримає заряд")


def test_tokenize_article_codes_split_and_match_query():
    doc = keyword.tokenize("Артикул OR-X2-BLK")
    query = keyword.tokenize("or-x2-blk")
    assert set(query) <= set(doc)


def test_tokenize_apostrophe_variants_are_equal():
    assert keyword.tokenize("звʼязок") == keyword.tokenize("зв'язок")


def test_stem_matches_inflections():
    assert keyword.tokenize("повернути")[0] == keyword.tokenize("повернення")[0]


def test_keyword_finds_refund_policy(built, chunks):
    kidx = keyword.build(chunks)
    hits = keyword.search(kidx, "повернення коштів за товар", top_k=3)
    assert hits, "BM25 не знайшов нічого"
    assert any("повернен" in h.chunk.source or "оплат" in h.chunk.source for h in hits)


def test_keyword_drops_zero_score_hits(chunks):
    kidx = keyword.build(chunks)
    assert keyword.search(kidx, "zzqxw ѣѣѣ", top_k=5) == []


# ---------- індекс ----------

def test_build_rejects_mismatched_counts(chunks):
    with pytest.raises(ValueError):
        index.build(chunks, np.ones((len(chunks) - 1, 4), dtype=np.float32), "m")


def test_build_rejects_zero_vector(chunks):
    vectors = np.ones((len(chunks), 4), dtype=np.float32)
    vectors[0] = 0
    with pytest.raises(ValueError):
        index.build(chunks, vectors, "m")


def test_save_load_roundtrip(built, tmp_path: Path):
    index.save(built, tmp_path)
    loaded = index.load(tmp_path)
    assert loaded.model_name == "stub-model"
    assert len(loaded) == len(built)
    np.testing.assert_allclose(loaded.vectors, built.vectors, atol=1e-6)
    assert loaded.chunks[0].metadata == built.chunks[0].metadata


def test_load_missing_index_gives_clear_error(tmp_path: Path):
    with pytest.raises(index.IndexNotBuiltError, match="ingest"):
        index.load(tmp_path / "nope")


def test_search_is_sorted_and_one_hit_per_document(built):
    q = _stub_encode(["повернення коштів"])[0]
    hits = index.search(built, q, top_k=10)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    sources = [h.chunk.source for h in hits]
    assert len(sources) == len(set(sources))


def test_threshold_cuts_low_scores(built):
    q = _stub_encode(["повернення коштів"])[0]
    hits = index.search(built, q, top_k=50, threshold=0.99)
    assert all(h.score >= 0.99 for h in hits)


def test_filter_applies_before_top_k(built):
    """Фільтр має заповнювати top-k відфільтрованими фрагментами."""
    q = _stub_encode(["інструкція до пристрою"])[0]
    hits = index.search(built, q, top_k=3, filters={"category": "інструкція"})
    assert len(hits) == 3
    assert all(h.chunk.metadata["category"] == "інструкція" for h in hits)


def test_unknown_filter_field_is_an_error(built):
    q = _stub_encode(["доставка"])[0]
    with pytest.raises(index.UnknownFilterError):
        index.search(built, q, filters={"catgory": "правила"})


def test_zero_query_vector_returns_nothing(built):
    assert index.search(built, np.zeros(DIM, dtype=np.float32)) == []


def test_dimension_mismatch_is_reported(built):
    with pytest.raises(index.IndexMismatchError):
        index.search(built, np.ones(7, dtype=np.float32))


# ---------- модель ----------

def test_missing_package_gives_model_unavailable(monkeypatch):
    embeddings.get_model.cache_clear()
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(embeddings.ModelUnavailableError):
        embeddings.get_model()
    embeddings.get_model.cache_clear()


# ---------- API ----------

def test_page_and_status_ok(client):
    assert client.get("/").status_code == 200
    body = client.get("/api/status").json()
    assert body["ready"] is True
    assert body["model_matches"] is True


def test_empty_query_is_400(client):
    assert client.post("/api/search", json={"query": "   "}).status_code == 400


def test_unknown_mode_is_400(client):
    assert client.post("/api/search", json={"query": "доставка", "mode": "magic"}).status_code == 400


def test_top_k_out_of_range_is_422(client):
    assert client.post("/api/search", json={"query": "доставка", "top_k": 0}).status_code == 422


def test_internal_audience_is_refused(client):
    r = client.post("/api/search", json={"query": "оператор", "filters": {"audience": "персонал"}})
    assert r.status_code == 400


def test_internal_document_never_returned(client):
    r = client.post("/api/search", json={"query": "внутрішня інструкція оператора", "mode": "both"})
    assert r.status_code == 200
    for key in ("semantic", "keyword"):
        for hit in r.json()[key]:
            assert hit["metadata"]["audience"] == "клієнти"


def test_archive_hidden_by_default_and_shown_on_request(client):
    query = {"query": "правила доставки 2025 архів", "mode": "keyword", "top_k": 20}
    hidden = client.post("/api/search", json=query).json()["keyword"]
    assert all(h["metadata"]["status"] == "чинний" for h in hidden)
    shown = client.post("/api/search", json={**query, "include_archive": True}).json()["keyword"]
    assert any(h["metadata"]["status"] == "архів" for h in shown)


def test_archive_filter_without_flag_is_400(client):
    r = client.post("/api/search", json={"query": "доставка", "filters": {"status": "архів"}})
    assert r.status_code == 400


def test_unknown_filter_field_is_400_from_api(client):
    r = client.post("/api/search", json={"query": "доставка", "filters": {"catgory": "правила"}})
    assert r.status_code == 400


def test_no_index_gives_503(client):
    app.state.index = None
    app.state.keyword_index = None
    app.state.load_error = "індекс не знайдено: виконайте python ingest.py"
    r = client.post("/api/search", json={"query": "доставка"})
    assert r.status_code == 503
    assert "ingest" in r.json()["detail"]


def test_model_mismatch_gives_503(client, built, monkeypatch):
    monkeypatch.setattr(embeddings, "MODEL_NAME", "other-model")
    r = client.post("/api/search", json={"query": "доставка", "mode": "semantic"})
    assert r.status_code == 503
    assert "ingest" in r.json()["detail"]


def test_keyword_mode_works_without_model(client, monkeypatch):
    monkeypatch.setattr(embeddings, "MODEL_NAME", "other-model")
    r = client.post("/api/search", json={"query": "повернення коштів", "mode": "keyword"})
    assert r.status_code == 200
    assert r.json()["semantic"] is None
    assert r.json()["keyword"]


def test_response_shape(client):
    r = client.post("/api/search", json={"query": "повернення коштів", "mode": "both"}).json()
    assert {"query", "semantic", "keyword", "elapsed", "filters"} <= set(r)
    assert {"embed", "semantic", "keyword"} <= set(r["elapsed"])
