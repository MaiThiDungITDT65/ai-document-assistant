"""Unit and real-embedding integration tests for embeddings, FAISS store, and retriever."""

from __future__ import annotations

import numpy as np
import pytest

from src.document_loader import load_document_from_bytes
from src.embeddings import EmbeddingService
from src.models import TextChunk
from src.retriever import SemanticRetriever
from src.text_splitter import TokenizerTextSplitter
from src.vector_store import FaissVectorStore, VectorStoreError
from tests.conftest import create_docx_bytes, create_vietnamese_pdf_bytes


class _FakeEmbedder:
    """Lightweight deterministic embedder for fast isolated retrieval unit tests."""

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self._mapping = mapping

    def embed_query(self, query: str) -> np.ndarray:
        vec = np.asarray(self._mapping[query], dtype=np.float32)
        return vec / np.linalg.norm(vec)


def _make_chunk(
    chunk_id: str,
    doc_id: str,
    text: str,
    *,
    doc_name: str = "sample.txt",
    location: str = "Dòng 1",
    content_hash: str = "hash",
) -> TextChunk:
    return TextChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        doc_name=doc_name,
        doc_type="txt",
        chunk_index=0,
        text=text,
        token_count=10,
        line_start=1,
        line_end=1,
        source_location=location,
        start_char=0,
        end_char=len(text),
        content_hash=content_hash,
    )


def test_vector_store_ranking_metadata_and_empty_behavior() -> None:
    """Verify ranking order, metadata fidelity, empty store handling, and top_k bounds."""
    store = FaissVectorStore(dimension=4)
    embedder = _FakeEmbedder({"q": [1.0, 0.0, 0.0, 0.0]})
    retriever = SemanticRetriever(
        embedder, store, default_top_k=5, default_similarity_threshold=0.35
    )

    empty_resp = retriever.retrieve("q")
    assert empty_resp.results == ()
    assert empty_resp.total_candidates == 0
    assert empty_resp.latency_ms >= 0.0

    with pytest.raises(ValueError, match="hợp lệ"):
        retriever.retrieve("   ")

    chunks = [
        _make_chunk("c1", "d1", "Đoạn ít liên quan", location="Dòng 1"),
        _make_chunk("c2", "d1", "Đoạn rất liên quan", location="Dòng 5"),
        _make_chunk("c3", "d2", "Đoạn không liên quan", location="Dòng 2"),
    ]
    vectors = np.asarray(
        [
            [0.6, 0.8, 0.0, 0.0],
            [0.98, 0.199, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    assert store.add_chunks(chunks, vectors) == 3
    assert store.ntotal == 3

    # Request top_k larger than available chunks and filter out c3 via threshold 0.35.
    resp = retriever.retrieve("q", top_k=10, similarity_threshold=0.35)
    assert resp.total_candidates == 3
    assert [r.chunk_id for r in resp.results] == ["c2", "c1"]
    assert [r.rank for r in resp.results] == [1, 2]
    assert resp.results[0].source_location == "Dòng 5"
    assert resp.results[0].similarity > resp.results[1].similarity

    # Threshold above all scores yields empty results cleanly.
    strict_resp = retriever.retrieve("q", similarity_threshold=0.999)
    assert strict_resp.results == ()


def test_document_filtering_not_excluded_by_global_top_k() -> None:
    """Filtering by doc_ids must evaluate matching documents before Top-k truncation."""
    store = FaissVectorStore(dimension=3)
    embedder = _FakeEmbedder({"q": [1.0, 0.0, 0.0]})
    retriever = SemanticRetriever(embedder, store, default_top_k=1, default_similarity_threshold=0.0)

    chunks = [
        _make_chunk("d1_c0", "doc_1", "Top global doc 1"),
        _make_chunk("d2_c0", "doc_2", "Target doc 2 best"),
        _make_chunk("d2_c1", "doc_2", "Target doc 2 second"),
    ]
    vectors = np.asarray(
        [
            [0.99, 0.1, 0.0],
            [0.70, 0.71, 0.0],
            [0.50, 0.86, 0.0],
        ],
        dtype=np.float32,
    )
    store.add_chunks(chunks, vectors)

    # With global top_k=1, doc_1 dominates; filtering to doc_2 must still return d2_c0.
    filtered = retriever.retrieve("q", top_k=1, doc_ids={"doc_2"})
    assert len(filtered.results) == 1
    assert filtered.results[0].doc_id == "doc_2"
    assert filtered.results[0].chunk_id == "d2_c0"


def test_duplicate_handling_removal_atomic_rebuild_and_isolation() -> None:
    """Verify duplicate docs, duplicate chunk text with distinct refs, removal, rollback, and isolation."""
    store_a = FaissVectorStore(dimension=3)
    store_b = FaissVectorStore(dimension=3)

    # Identical chunk text/content_hash across two chunks of the SAME new document must both remain.
    doc1_chunks = [
        _make_chunk("d1_c0", "doc_1", "Nội dung giống nhau", location="Dòng 1", content_hash="same"),
        _make_chunk("d1_c1", "doc_1", "Nội dung giống nhau", location="Dòng 9", content_hash="same"),
    ]
    vecs = np.asarray([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)

    assert store_a.add_chunks(doc1_chunks, vecs) == 2
    assert store_b.ntotal == 0  # Independent instances do not share state.

    # Re-adding the same doc_id is skipped when skip_duplicate_docs=True.
    assert store_a.add_chunks(doc1_chunks, vecs, skip_duplicate_docs=True) == 0
    assert store_a.ntotal == 2

    # Invalid rebuild leaves existing index state completely intact.
    with pytest.raises(VectorStoreError):
        store_a.rebuild(
            [_make_chunk("bad", "doc_x", "bad")],
            np.asarray([[np.nan, 0.0, 0.0]], dtype=np.float32),
        )
    assert store_a.ntotal == 2
    assert store_a.document_ids == ("doc_1",)

    # Add a second document then remove the first; verify index rebuilds accurately.
    doc2_chunk = [_make_chunk("d2_c0", "doc_2", "Tài liệu hai", location="Dòng 1")]
    store_a.add_chunks(doc2_chunk, np.asarray([[0.0, 1.0, 0.0]], dtype=np.float32))
    assert store_a.ntotal == 3

    removed = store_a.remove_document("doc_1")
    assert removed == 2
    assert store_a.ntotal == 1
    assert store_a.document_ids == ("doc_2",)

    store_a.clear()
    assert store_a.ntotal == 0
    assert store_a.chunk_count == 0


def test_real_embedding_properties_and_batching(
    cached_embedding_service: EmbeddingService,
) -> None:
    """Verify real 384-dim float32 C-contiguous normalized vectors and batch consistency."""
    texts = [
        "Quy định mượn giáo trình tại thư viện đại học.",
        "Scholarship eligibility requires a GPA of 3.2 or higher.",
        "Lịch sinh hoạt câu lạc bộ lập trình vào chiều thứ Bảy.",
    ]
    embs_batch = cached_embedding_service.embed_texts(texts, batch_size=2)
    empty_embs = cached_embedding_service.embed_texts([])

    assert cached_embedding_service.loaded_from_local_cache is True
    assert cached_embedding_service.device == "cpu"
    assert empty_embs.shape == (0, 384)
    assert empty_embs.dtype == np.float32
    assert embs_batch.shape == (3, 384)
    assert embs_batch.dtype == np.float32
    assert embs_batch.flags["C_CONTIGUOUS"]
    assert np.allclose(np.linalg.norm(embs_batch, axis=1), 1.0, atol=1e-5)

    q_vec = cached_embedding_service.embed_query("Quy định thư viện")
    assert q_vec.shape == (384,)
    assert q_vec.dtype == np.float32
    assert np.isclose(np.linalg.norm(q_vec), 1.0, atol=1e-5)


def test_end_to_end_multilingual_rag_retrieval_smoke(
    cached_embedding_service: EmbeddingService,
) -> None:
    """End-to-end Phase 2 integration test with fictional PDF, DOCX, and TXT documents."""
    pdf_doc = load_document_from_bytes(
        "thu_vien_gia_lap.pdf",
        create_vietnamese_pdf_bytes(
            [
                "Tài liệu giả lập: Sinh viên bậc đại học được mượn tối đa 5 cuốn sách giáo trình "
                "trong thời hạn 14 ngày tại thư viện trung tâm.",
                "Tài liệu giả lập: Phòng đọc yên tĩnh mở cửa từ 7 giờ 30 đến 21 giờ từ thứ Hai đến thứ Bảy.",
            ]
        ),
    )
    docx_doc = load_document_from_bytes(
        "hoc_bong_gia_lap.docx",
        create_docx_bytes(
            [
                "Tài liệu giả lập: Học bổng khuyến khích học tập cấp cho sinh viên đạt điểm trung bình "
                "học kỳ từ 3.20 trở lên và điểm rèn luyện loại Tốt.",
                "Fictional policy note: International exchange fellowships require an English proficiency "
                "certificate equivalent to IELTS 6.5 and two faculty recommendation letters.",
            ]
        ),
    )
    txt_doc = load_document_from_bytes(
        "cau_lac_bo_gia_lap.txt",
        (
            "Tài liệu giả lập: Câu lạc bộ Robotics tổ chức thực hành lắp ráp robot tự hành vào sáng Chủ nhật.\n"
            "Thành viên mới cần tham dự buổi định hướng an toàn phòng lab."
        ).encode("utf-8"),
    )

    splitter = TokenizerTextSplitter(
        cached_embedding_service.tokenizer,
        max_seq_length=cached_embedding_service.max_seq_length,
        chunk_size=110,
        chunk_overlap=25,
    )
    chunks = splitter.split_documents([pdf_doc, docx_doc, txt_doc])

    assert len(chunks) >= 4
    assert all(chunk.token_count <= 128 for chunk in chunks)

    chunk_embeddings = cached_embedding_service.embed_texts(
        [chunk.text for chunk in chunks],
        batch_size=32,
    )
    store = FaissVectorStore(dimension=cached_embedding_service.dimension)
    added = store.add_chunks(chunks, chunk_embeddings)
    assert added == len(chunks)
    assert store.ntotal == len(chunks)

    retriever = SemanticRetriever(
        cached_embedding_service,
        store,
        default_top_k=5,
        default_similarity_threshold=0.35,
    )

    # 1. Vietnamese query matching PDF page 1
    vn_resp = retriever.retrieve("Sinh viên được mượn tối đa bao nhiêu cuốn sách ở thư viện?")
    assert len(vn_resp.results) >= 1
    assert vn_resp.results[0].doc_name == "thu_vien_gia_lap.pdf"
    assert vn_resp.results[0].page_number == 1
    assert vn_resp.results[0].source_location == "Trang 1"
    assert vn_resp.results[0].similarity >= 0.35

    # 2. Cross-lingual Vietnamese query matching English DOCX paragraph
    cross_resp = retriever.retrieve("Học bổng trao đổi quốc tế yêu cầu chứng chỉ tiếng Anh IELTS bao nhiêu?")
    assert len(cross_resp.results) >= 1
    assert cross_resp.results[0].doc_name == "hoc_bong_gia_lap.docx"
    assert "IELTS 6.5" in cross_resp.results[0].text
    assert cross_resp.results[0].page_number is None

    # 3. Document removal updates FAISS index cleanly
    removed = store.remove_document(pdf_doc.doc_id)
    assert removed >= 2
    assert store.ntotal == len(chunks) - removed
    assert pdf_doc.doc_id not in store.document_ids
