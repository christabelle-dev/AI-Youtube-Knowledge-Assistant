import sys
import types

from sqlalchemy.dialects import postgresql

from app.models import TranscriptChunk
from app.services import HashEmbeddingProvider, SentenceTransformerEmbeddingProvider


def test_hash_test_provider_uses_768_dimensions_for_documents_and_queries():
    provider = HashEmbeddingProvider()
    assert provider.dimensions == 768
    assert len(provider.embed_documents(["transcript passage"])[0]) == 768
    assert len(provider.embed_query("retrieval question")) == 768


def test_bge_provider_uses_instruction_for_query_but_not_document(monkeypatch):
    captured: list[list[str]] = []

    class FakeVectors(list):
        def tolist(self): return self

    class FakeSentenceTransformer:
        def __init__(self, model_name): self.model_name = model_name
        def get_sentence_embedding_dimension(self): return 768
        def encode(self, texts, normalize_embeddings):
            assert normalize_embeddings is True
            captured.append(texts)
            return FakeVectors([[0.0] * 768 for _ in texts])

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeSentenceTransformer))
    provider = SentenceTransformerEmbeddingProvider("BAAI/bge-base-en-v1.5", 768, "Represent this sentence for searching relevant passages: ")
    assert provider.dimensions == 768
    assert len(provider.embed_documents(["transcript passage"])[0]) == 768
    assert len(provider.embed_query("retrieval question")) == 768
    assert captured[0] == ["transcript passage"]
    assert captured[1] == ["Represent this sentence for searching relevant passages: retrieval question"]


def test_pgvector_schema_expects_768_dimensions():
    vector_type = TranscriptChunk.__table__.c.embedding.type
    assert vector_type.compile(dialect=postgresql.dialect()) == "VECTOR(768)"
