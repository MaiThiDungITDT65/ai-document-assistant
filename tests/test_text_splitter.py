"""Unit and tokenizer verification tests for Phase 2 text splitting."""

from __future__ import annotations

import pytest

from src.document_loader import load_document_from_bytes
from src.text_splitter import TokenizerTextSplitter
from tests.conftest import create_docx_bytes, create_vietnamese_pdf_bytes


def test_splitter_parameter_validation(cached_embedding_service) -> None:
    """Invalid chunk size, overlap, or exceeding effective max tokens must raise ValueError."""
    tok = cached_embedding_service.tokenizer

    with pytest.raises(ValueError):
        TokenizerTextSplitter(tok, max_seq_length=128, chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError):
        TokenizerTextSplitter(tok, max_seq_length=128, chunk_size=50, chunk_overlap=-1)

    with pytest.raises(ValueError):
        TokenizerTextSplitter(tok, max_seq_length=128, chunk_size=50, chunk_overlap=50)

    # max_seq_length=128 with 2 special tokens -> effective limit is 126 content tokens.
    with pytest.raises(ValueError, match="126"):
        TokenizerTextSplitter(tok, max_seq_length=128, chunk_size=127, chunk_overlap=10)


def test_long_vietnamese_paragraph_chunking_respects_max_seq_length(
    cached_embedding_service,
) -> None:
    """Verify every chunk fits strictly within max_seq_length=128 using actual tokenizer."""
    splitter = TokenizerTextSplitter(
        cached_embedding_service.tokenizer,
        max_seq_length=cached_embedding_service.max_seq_length,
        chunk_size=110,
        chunk_overlap=25,
    )

    sentence = (
        "Sinh viên ngành Trí tuệ nhân tạo cần hoàn thành tối thiểu 128 tín chỉ "
        "bao gồm các học phần toán học, lập trình Python, học máy và xử lý ngôn ngữ tự nhiên. "
    )
    long_paragraph = "Tài liệu giả lập: " + (sentence * 14)
    doc = load_document_from_bytes("ai_curriculum.docx", create_docx_bytes([long_paragraph]))

    chunks = splitter.split_document(doc)

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.chunk_id == f"{doc.doc_id}_c{idx:04d}"
        assert chunk.text.strip() != ""
        assert chunk.page_number is None
        assert chunk.paragraph_number == 1
        assert chunk.source_location == "Đoạn 1"
        assert 0 <= chunk.start_char < chunk.end_char <= len(doc.segments[0].text)

        # Direct verification with the real model tokenizer including special tokens.
        recounted = splitter.count_tokens(chunk.text, include_special_tokens=True)
        assert chunk.token_count == recounted
        assert recounted <= cached_embedding_service.max_seq_length
        assert recounted <= splitter.chunk_size + splitter.num_special_tokens


def test_configurable_overlap_carries_context_between_chunks(
    cached_embedding_service,
) -> None:
    """Non-zero overlap produces shared trailing/leading tokens while zero overlap does not."""
    tok = cached_embedding_service.tokenizer
    text = " ".join(f"mục_{i}_quy_định_học_vụ" for i in range(1, 70))
    doc = load_document_from_bytes("overlap_test.txt", text.encode("utf-8"))

    splitter_with_overlap = TokenizerTextSplitter(
        tok, max_seq_length=128, chunk_size=60, chunk_overlap=20
    )
    splitter_no_overlap = TokenizerTextSplitter(
        tok, max_seq_length=128, chunk_size=60, chunk_overlap=0
    )

    chunks_ov = splitter_with_overlap.split_document(doc)
    chunks_no_ov = splitter_no_overlap.split_document(doc)

    assert len(chunks_ov) > len(chunks_no_ov) >= 2
    # Second chunk with overlap must start earlier in the source text than without overlap.
    assert chunks_ov[1].start_char < chunks_ov[0].end_char


def test_pdf_page_boundaries_and_stable_chunk_ids(cached_embedding_service) -> None:
    """PDF chunks must never merge across pages and chunk IDs must be deterministic."""
    pages = [
        "Trang một: Quy định mượn sách thư viện cho sinh viên năm nhất.",
        "Trang hai: Quy định phòng đọc tự học mở cửa từ 7 giờ sáng đến 21 giờ tối.",
    ]
    pdf_bytes = create_vietnamese_pdf_bytes(pages)
    doc = load_document_from_bytes("library.pdf", pdf_bytes)

    splitter = TokenizerTextSplitter(
        cached_embedding_service.tokenizer,
        max_seq_length=128,
        chunk_size=110,
        chunk_overlap=25,
    )
    chunks_run_1 = splitter.split_document(doc)
    chunks_run_2 = splitter.split_document(doc)

    assert len(chunks_run_1) == 2
    assert chunks_run_1[0].page_number == 1
    assert chunks_run_1[0].source_location == "Trang 1"
    assert chunks_run_1[1].page_number == 2
    assert chunks_run_1[1].source_location == "Trang 2"
    assert [c.chunk_id for c in chunks_run_1] == [c.chunk_id for c in chunks_run_2]
